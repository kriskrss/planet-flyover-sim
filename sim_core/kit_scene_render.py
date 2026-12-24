"""Draws a kit_scene film with the parts of the approved films.

Stars, black holes, the grid and planets come from the weight grid ladder and
the Sun voyage. This file only arranges them, so their look stays the same.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy import ndimage

from sim_core import kit_probe as kp
from sim_core import kit_scene as ks
from sim_core import kit_tags
from sim_core import rippling_galaxy as rg
from sim_core import solar_paths as sp
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _resize_linear,
    require_mlx,
)
from sim_core.milky_way_band import band_axes, draw_band, make_band
from sim_core.sun_voyage_render import TEXTURE, TRAIL_RGB, VoyageRenderer, make_galaxy
from sim_core.well_grid_render import _SHEET_SOURCE, _STAR_SOURCE, DISC_OUT_RG, WellGridRenderer

GALAXY_STARS = 1_200_000
GALAXY_DIST = 1500.0  # the galaxy sits this far behind the scene, a little high
# Glow on the grid and trail colour: linear colour, strength.
GLOW = {"sun": ((1.0, 0.50, 0.12), 3.2), "white_dwarf": ((0.55, 0.75, 1.0), 4.0),
        "red_giant": ((1.0, 0.20, 0.05), 2.6), "black_hole": ((1.0, 0.52, 0.20), 3.0),
        "point": ((1.0, 1.0, 1.0), 0.5), "voyager": ((0.45, 0.95, 0.90), 0.5)}


def fill_gaps(img: np.ndarray) -> np.ndarray:
    """Fill large black unmapped areas of a map from their surroundings."""
    parts, n = ndimage.label(img.max(axis=2) < 0.0022)
    big = np.flatnonzero(np.bincount(parts.ravel())[1:] > 5000) + 1 if n else []
    hole = ndimage.binary_dilation(np.isin(parts, big), iterations=6)
    if not hole.any():
        return img
    near = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
    filled = img[near[0], near[1]]
    soft = ndimage.gaussian_filter(filled, (14, 14, 0), mode=("nearest", "wrap", "nearest"))
    edge = np.clip(ndimage.distance_transform_edt(hole) / 10.0, 0.0, 1.0)[..., None]
    return filled * (1.0 - edge) + soft * edge


def shine(b: Any) -> np.ndarray:
    """Colour of a body's trail."""
    return np.asarray(b.colour if b.look == "point" else glow(b.look)[0])


def glow(look: str) -> tuple[tuple[float, float, float], float]:
    return GLOW.get(look) or (TRAIL_RGB[look.title()], 0.65)


class KitRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX, view: int = 0) -> None:
        m = self.m = require_mlx()
        pictures = ks.views(spec, actor)
        self.other = KitRenderer(spec, actor, width, height, rt, 1) \
            if view == 0 and actor.split else None
        whole, (spec, actor, self.edges) = spec, pictures[view]
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ks.rig_for(spec, width, height)
        self.where = ks.camera_lookup(actor)
        self.fps = float(spec.fps)
        self.swarms = [(s, ks.swarm_orbits(s, actor)) for s in actor.swarms]
        self.swarm_light = 0.0
        self.tags = kit_tags.plan(whole, actor, ks.screen_track(
            spec, actor, width, height, self.edges),
                                  width, height) if any(b.tag for b in actor.bodies) else {}
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        root = Path(__file__).resolve().parent.parent / "data" / "textures"

        def tex(stem: str) -> np.ndarray:
            img = np.asarray(Image.open(root / f"{stem}.jpg").convert("RGB"), np.float32) / 255
            return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)

        self.tex = {}
        for b in actor.bodies:
            if ks.kind(b) == "planet":
                img = tex(TEXTURE.get(b.look.title(), f"2k_{b.look}"))
                if b.look == "earth":
                    cloud = tex("2k_earth_clouds")
                    img = img * (1 - 0.9 * cloud) + 0.9 * cloud
                if b.look in ("europa", "callisto"):
                    img = fill_gaps(img)
                self.tex[b.look.title()] = m.array(img.astype(np.float32))
        ring = np.asarray(Image.open(root / "2k_saturn_ring_alpha.png").convert("RGBA"),
                          np.float32) / 255.0
        self.ring = m.array(ring[ring.shape[0] // 2] ** np.array([2.2, 2.2, 2.2, 1.0]))
        self.sheet_kernel = m.fast.metal_kernel(
            name="kit_sheet", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_SHEET_SOURCE)
        self.star_kernel = m.fast.metal_kernel(
            name="kit_star", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        rng = np.random.default_rng(7)
        d = rng.normal(size=(14000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.03 + 0.55 * rng.random(14000) ** 9
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((14000, 1)) * [0.2, 0.0, -0.3]
        if actor.backdrop == "milky_way":
            self.band = make_band(np.random.default_rng(19), band_axes(*actor.milky_way_deg))
        if actor.shells or any(b.look == "voyager" for b in actor.bodies):
            self.craft_kernel, self.shell_kernel = kp.make_kernels(m)
        self.shells = [(s, kp.make_grains(s, i) if s.look == "grains" else None,
                        ks.pierced(actor, s) if s.pierced_by else None)
                       for i, s in enumerate(actor.shells)]
        self.belts = [(s, self._make_belt(s, i)) for i, s in enumerate(actor.belts)]
        self.lean = None
        if actor.galaxy:
            self.per_point = 1.5e6 / actor.galaxy.star_count
            self.flat = {k: m.array(v) for k, v in rg.make_points(
                actor.galaxy.star_count).items()}
            self.polar = {}
            for k in ("stars", "gas", "dust"):
                p = self.flat[k] / rg.UNITS_PER_KPC
                self.polar[k] = (m.sqrt(p[:, 0] ** 2 + p[:, 1] ** 2),
                                 math.pi - m.arctan2(p[:, 1], p[:, 0]), p[:, 2])
        if actor.backdrop == "galaxy":
            self.per_point = 1.5e6 / GALAXY_STARS
            self.g = {k: m.array(v) for k, v in make_galaxy(GALAXY_STARS).items()}

    def _pole(self, name: str) -> np.ndarray:
        return self.lean if self.lean is not None else super()._pole(name)

    def _make_belt(self, s, seed: int) -> dict[str, Any]:
        rng, f = np.random.default_rng(50 + seed), np.float32
        mid, half = 0.5 * (s.radius[0] + s.radius[1]), 0.5 * (s.radius[1] - s.radius[0])
        r = mid + half * np.clip(rng.normal(0.0, 0.45, s.count), -1.0, 1.0)
        sparkle = 0.25 + rng.pareto(2.1, s.count).clip(0.0, 14.0)
        rgb = np.asarray(s.colour) * (1.0 + rng.uniform(-0.25, 0.25, (s.count, 1)))
        return {k: self.m.array(v.astype(f)) for k, v in {
            "r": r, "a": rng.uniform(0.0, 2.0 * math.pi, s.count),
            "w": 2.0 * math.pi / s.period_sec * (r / s.radius[0]) ** -1.5,
            "z": rng.normal(0.0, 0.5, s.count) * s.thickness * r,
            "rgb": rgb * sparkle[:, None]}.items()}

    def belt_light(self, t: float, cam, bodies):
        """Every belt's grains, each on its own circle, hidden behind bodies."""
        m, img = self.m, 0.0
        for s, g in self.belts:
            a = g["a"] + g["w"] * t
            x, y, z = g["r"] * m.cos(a), g["r"] * m.sin(a), g["z"]
            ct, st = math.cos(math.radians(s.tilt_deg)), math.sin(math.radians(s.tilt_deg))
            y, z = y * ct - z * st, y * st + z * ct
            cn, sn = math.cos(math.radians(s.turn_deg)), math.sin(math.radians(s.turn_deg))
            x, y = x * cn - y * sn, x * sn + y * cn
            home = next(b for b in bodies if b["name"].lower() == s.around.lower())["p"]
            pts = m.stack([x, y, z], axis=1) + m.array(home.astype(np.float32))
            sx, sy, depth = self.project_gpu(cam, pts)
            near = m.clip(cam["dist"] / m.maximum(depth, 0.05), 0.2, 4.0)
            # The same total light whether the belt fills the screen or sits far away.
            wide = cam["f"] * s.radius[1] / cam["dist"] / (400.0 * self.sc)
            amp = 0.16 * s.brightness * (60_000 / s.count) * min(max(wide, 0.15), 3.0) ** 1.2 \
                * near * m.clip(depth / (0.04 * cam["dist"]) - 1.0, 0.0, 1.0)
            for b in bodies:
                if b["r_px"] > 0.8:
                    amp = m.where((depth > b["z"]) & (
                        (sx - b["x"]) ** 2 + (sy - b["y"]) ** 2 < b["r_px"] ** 2), 0.0, amp)
            img = img + self.splat(sx, sy, g["rgb"] * amp[:, None],
                                   0.72 * max(self.sc, 0.65), reach=1)
        return img

    def shell_light(self, t: float, cam, bodies):
        """Glowing bubbles and clouds of specks, see-through, over the bodies."""
        m, img = self.m, 0.0
        for s, grains, hit in self.shells:
            show = kp.shown(s, t) * s.brightness
            if show <= 0.0:
                continue
            home = next(b for b in bodies if b["name"].lower() == s.around.lower())["p"]
            k = self.actor.units_per_au if self.actor.dates else 1.0
            if grains is None:
                radius = s.radius[1] * k
                away = float(np.linalg.norm(home - cam["pos"]))
                seen = cam["f"] * radius / max(away, 1e-6)
                show *= min(max((seen / self.sc - 4.0) / 26.0, 0.0), 1.0)
                if show <= 0.0:
                    continue
                age = t - hit[0] if hit else -1.0
                flash = [*hit[1], 2.8 * show * min(age / 0.12, 1.0), age] if 0.0 < age < 6.0 \
                    else [0.0, 0.0, 1.0, 0.0, 0.0]
                img = img + self._kernel(self.shell_kernel, [
                    self.w, self.h, cam["cx"], cam["cy"], cam["f"], *cam["axes"].reshape(-1),
                    *(home - cam["pos"]), radius, *s.colour, show, t, *flash], 3)
                continue
            a = grains["turn"] * t
            p = grains["p"] * k
            p = np.stack([p[:, 0] * np.cos(a) - p[:, 1] * np.sin(a),
                          p[:, 0] * np.sin(a) + p[:, 1] * np.cos(a), p[:, 2]], 1) + home
            x, y, z = self.project(cam, p)
            ok = (z > 0.0) & (np.abs(x - self.w / 2) < self.w) & (np.abs(y - self.h / 2) < self.h)
            # Brighter while the camera is still inside the cloud, so the view is never empty.
            inside = 1.0 - min(cam["dist"] / (s.radius[1] * k), 1.0)
            near = np.clip(cam["dist"] / np.maximum(z[ok], 1e-6), 0.4 + 0.8 * inside, 3.0)
            near = near * (0.62 + 0.38 * inside)
            level = 0.10 * show * near * np.clip(z[ok] / (0.05 * cam["dist"]) - 1.0, 0.0, 1.0)
            img = img + self.splat(*(m.array(v[ok].astype(np.float32)) for v in (x, y)),
                                   m.array((grains["rgb"][ok] * level[:, None]).astype(np.float32)),
                                   0.78 * max(self.sc, 0.65), reach=1)
        return img

    def _link(self, t: float, cam, b, d, bodies, xs, ys, cols) -> None:
        """A dashed line across the gap to another body, drawn out from it as this one shows."""
        home = next(o for o in bodies if o["name"].lower() == b.link.lower())
        show = self._show(b, t)
        if show <= 0.0 or min(home["z"], d["z"]) <= 0.0:
            return
        # Even dashes on screen, so the line reads the same however far off it is.
        f = np.linspace(0.0, 1.0, 1600)
        gap = math.hypot(d["x"] - home["x"], d["y"] - home["y"]) / self.sc
        clear = max(d["r_px"], home["r_px"]) / self.sc + 22.0
        dash = np.clip((0.5 - np.abs(np.mod(f * gap / 21.0, 1.0) - 0.5) - 0.2) / 0.08, 0.0, 1.0)
        level = 0.5 * dash * np.clip((show - f) * 12.0, 0.0, 1.0) * (
            f * gap > clear) * ((1.0 - f) * gap > clear)
        self._line(home["x"] + f * (d["x"] - home["x"]), home["y"] + f * (d["y"] - home["y"]),
                   np.full(len(f), 1.0), np.full(len(f), 1.5 * self.sc), level,
                   (0.72, 0.84, 1.0), [], b.name, xs, ys, cols)

    def _dated_trail(self, t: float, cam, b, bodies, xs, ys, cols) -> None:
        """The real path behind a body: a comet tail for planets, a full line for a craft."""
        if b.trail_years <= 0.0 or kp.shown(b, t) <= 0.0:
            return
        year = float(sp.year_at(self.actor.dates, t))
        lap, back = sp.lap_years(b.path), np.linspace(0.0, 1.0, 1500)
        even = 0.0
        if lap:
            step = float(sp.year_at(self.actor.dates, t)
                         - sp.year_at(self.actor.dates, t - 1.0 / self.fps))
            even = float(np.clip((step / lap - 0.03) / 0.05, 0.0, 1.0))
            years = b.trail_years + max(lap - b.trail_years, 0.0) * even
            at = year - years * back
            level = 0.42 * (1.0 - back) ** 1.4 * (1.0 - even) + 0.13 * even
        else:
            # Steps grow with age, so the bends by the planets stay smooth up close.
            start = max(year - b.trail_years, sp.span_years(b.path)[0])
            at = np.concatenate([np.linspace(year, max(year - 0.4, start), 500),
                                 np.linspace(max(year - 0.4, start), start, 2500)[1:]])
            level = 0.80 - 0.42 * np.linspace(0.0, 1.0, len(at))
        x, y, z = self.project(cam, self.actor.units_per_au * sp.place_au(b.path, at))
        self._line(x, y, z, np.full(len(at), (2.6 if not lap else 1.3) * self.sc),
                   level * kp.shown(b, t), glow(b.look)[0], bodies, b.name, xs, ys, cols)

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, self.where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        dist = self.rig.evaluate_spherical(t)[0]
        # On the grid far things sink into the dark, as in the weight ladder.
        reach = 42.0 + 1.9 * dist if self.actor.grid else 1e12 if self.actor.dates else 1e6
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "reach": reach, "cx": 0.5 * self.w + jitter[0],
                "cy": 0.5 * sum(self.edges(t)) * self.h + jitter[1], "dist": dist}

    def bodies_at(self, t: float, cam) -> list[dict[str, Any]]:
        out = []
        for i, (b, p) in enumerate(zip(self.actor.bodies, ks.positions(self.actor, t))):
            x, y, z = (float(v) for v in self.project(cam, p))
            r = b.radius
            r_px = cam["f"] * r / math.sqrt(max(z * z - r * r, 1e-4 * r * r)) if z > r else 0.0
            out.append({"name": b.name, "look": b.look, "i": i, "p": p, "x": x, "y": y, "z": z,
                        "r": r, "kind": ks.kind(b),
                        "style": ks.STARS.get(b.look, b.look.title()),
                        "r_px": float(ks.drawn_px(b, r_px, self.w, t)) if z > r else 0.0,
                        "blur": float(ks.blur(self.actor, t, ks.real_orbit(self.actor, b)[
                            "period"], self.fps)) if b.orbit and b.orbit.real else 0.0})
        return out

    def grid_sheet(self, t: float, cam, bodies):
        table, rows, lamps = ks.well_table(self.actor, t), [], []
        for b in bodies:
            rows += [*table[b["i"]], b["x"], b["y"], max(b["r_px"], 1e-3),
                     b["z"] if b["z"] > b["r"] else -1.0, 0.5 * DISC_OUT_RG * 1.25]
            rgb, level = glow(b["look"])
            lamps += [*rgb, level]
        out = self._kernel(self.sheet_kernel, [
            self.w, self.h, cam["cx"], cam["cy"], cam["f"], *cam["pos"],
            *cam["axes"].reshape(-1), cam["reach"], len(bodies), *rows, *lamps], 8)
        return (out[..., :3], out[..., 3:4]), (out[..., 4:7], out[..., 7:8])

    def galaxy(self, cam):
        """The approved galaxy, always behind the scene; it turns with the camera."""
        m = self.m
        far = {**cam, "pos": GALAXY_DIST * (cam["axes"][2] - 0.16 * cam["axes"][1])}
        gas, tau = self.smooth_layers(far)
        img = (self.points(far, *self.visible_stars(far)) + gas) * m.exp(
            -tau * m.array([0.80, 1.05, 1.35]))
        return 0.8 * img / (1.0 + img.max(axis=-1, keepdims=True) / 0.85)

    def bend_galaxy(self, t: float, cam) -> None:
        """Turn the disc, lift every star with the warp and wave, and draw its gas."""
        m, g = self.m, self.actor.galaxy
        myr = t * g.myr_per_sec
        turn = 2.0 * math.pi * myr / rg.LAP_MYR
        self.g = dict(self.flat)
        tint = g.tint * float(rg.grown(g.tint_sec, t))
        lines = g.lines * float(rg.grown(g.stretch_sec, t))
        for k, (r, phi0, z0) in self.polar.items():
            phi = phi0 + turn
            lift = rg.height_kpc(g, r, phi, myr, m)
            ang = math.pi - phi
            self.g[k] = m.stack([r * m.cos(ang), r * m.sin(ang),
                                 z0 + float(rg.gain(g, t)) * lift], axis=1) * rg.UNITS_PER_KPC
            if k != "dust" and tint > 0.0:
                q = (m.clip(rg.wave_kpc(r, phi, myr, m) / rg.WAVE_KPC, -1.0, 1.0)
                     if g.wave else m.tanh(lift / 0.4))[:, None]
                rgb = self.flat[k + "_rgb"]
                level = rgb.mean(axis=1, keepdims=True)
                up = tint * m.maximum(q, 0.0) ** 1.5
                rgb = rgb * m.exp(-1.3 * tint * m.maximum(-q, 0.0))
                self.g[k + "_rgb"] = rgb * (1.0 - up) + up * level * m.array(
                    [1.0, 0.56, 0.16]) * (4.5 + 3.5 * m.clip((r - 9.0) / 2.0, 0.0, 1.0)[:, None])
        m.eval(self.g)
        self.gas, self.tau = self.smooth_layers(cam)
        self.near_stars = self.visible_stars(cam)
        m.eval(self.gas, self.tau, *self.near_stars)
        self.guides = m.zeros((self.h, self.w, 3))
        if lines > 0.0:
            xs, ys, cols = [], [], []
            phi = np.linspace(0.0, 2.0 * math.pi, 361)
            rings = [(np.full(361, float(r)), phi) for r in range(5, 17)]
            out = np.linspace(4.5, 16.0, 90)
            rings += [(out, np.full(90, a)) for a in np.arange(24) * math.pi / 12.0 + turn]
            for r, a in rings:
                x, y, z = self.project(cam, rg.surface(g, r, a, t))
                high = np.tanh(rg.height_kpc(g, r, a, myr) / 0.35)
                if g.wave and tint > 0.0:
                    high += tint * (rg.wave_kpc(r, a, myr) / rg.WAVE_KPC - high)
                fade = np.clip((r - 4.5) / 3.0, 0.0, 1.0) * np.clip((16.6 - r) / 2.0, 0.15, 1.0)
                for sign, rgb in ((1.0, (1.0, 0.62, 0.22)), (-1.0, (0.24, 0.46, 1.0))):
                    level = 0.26 * lines * fade * np.clip(0.5 + sign * high, 0.0, 1.0)
                    self._line(x, y, z, np.full(len(r), self.sc), level, rgb, [], None,
                               xs, ys, cols)
            if xs:
                self.guides = self._draw_lines(xs, ys, cols)
        m.eval(self.guides)

    def disc(self, cam):
        m = self.m
        img = (self.points(cam, *self.near_stars) + self.gas) * m.exp(
            -self.tau * m.array([0.80, 1.05, 1.35])) * self.actor.galaxy.brightness
        return img + self.guides

    def trails(self, t: float, cam, bodies):
        m = self.m
        xs, ys, cols = [], [], []
        for b, d in zip(self.actor.bodies, bodies):
            if b.link:
                self._link(t, cam, b, d, bodies, xs, ys, cols)
            if b.path:
                self._dated_trail(t, cam, b, bodies, xs, ys, cols)
                continue
            if b.ahead_sec > 0.0:
                self._ahead(t, cam, b, d, bodies, xs, ys, cols)
            if b.orbit and b.orbit.real:
                self._real_trail(t, cam, b, d, bodies, xs, ys, cols)
                continue
            if b.trail_sec <= 0.0:
                continue
            at = np.linspace(t, t - b.trail_sec, 700)
            p = self.seen_from(ks.flat_position(self.actor, b, at), at)
            p = p + (d["p"] - p[0]) * [0.0, 0.0, 1.0]
            x, y, z = self.project(cam, p)
            back = np.linspace(0.0, 1.0, len(at))
            width = np.clip(cam["f"] * 0.045 * b.radius / np.maximum(z, 0.05), 1.2 * self.sc,
                            3.0 * self.sc) * (1.0 - 0.6 * back)
            self._line(x, y, z, width, 0.55 * (1.0 - back) ** 1.6, glow(b.look)[0], bodies,
                       b.name, xs, ys, cols)
        return self._draw_lines(xs, ys, cols)

    @staticmethod
    def _show(b: Any, t: float) -> float:
        a = float(np.clip((t - b.show_sec) / 1.5, 0.0, 1.0)) if b.show_sec > 0 else 1.0
        return a if b.hide_sec is None else a * float(np.clip((b.hide_sec - t) / 1.5, 0.0, 1.0))

    def _real_trail(self, t, cam, b, d, bodies, xs, ys, cols) -> None:
        """Trail and dashed path of a real moon, measured in laps."""
        show = self._show(b, t)
        if show <= 0.0:
            return
        now, lap = ks.days(self.actor, t), ks.real_orbit(self.actor, b)["period"]
        far = np.linspace(0.0, 1.0, 900)
        if b.trail_laps > 0.0:
            laps = b.trail_laps + (1.0 - b.trail_laps) * d["blur"]
            x, y, z = self.project(cam, ks.on_day(self.actor, b, now - lap * laps * far))
            level = show * (0.62 * (1.0 - far) ** 1.5 * (1.0 - d["blur"]) + 0.18 * d["blur"])
            self._line(x, y, z, np.full(len(far), 1.5 * self.sc), level, shine(b), bodies, b.name,
                       xs, ys, cols)
        if b.ahead_laps > 0.0 and d["blur"] < 1.0:
            day = now + lap * b.ahead_laps * far
            x, y, z = self.project(cam, ks.on_day(self.actor, b, day))
            beat = np.mod(day / (lap / 48.0), 1.0)
            dash = np.clip((0.5 - np.abs(beat - 0.5) - 0.20) / 0.05, 0.0, 1.0)
            self._line(x, y, z, np.full(len(far), 1.2 * self.sc), 0.5 * show * dash * (
                1.0 - far) ** 0.7 * (1.0 - d["blur"]), 0.5 * shine(b) + 0.5, bodies, b.name,
                xs, ys, cols)

    def seen_from(self, p, at):
        """Paths as someone riding on ``trails_from`` sees them."""
        if not self.actor.trails_from:
            return p
        rider = next(b for b in self.actor.bodies
                     if b.name.lower() == self.actor.trails_from.lower())
        track = ks.flat_position(self.actor, rider, at)
        return p - track + track[0]

    def _ahead(self, t: float, cam, b, d, bodies, xs, ys, cols) -> None:
        """The path still to come: dashes fixed in space, fading with distance."""
        at = np.linspace(t, t + b.ahead_sec, 1400)
        p = self.seen_from(ks.flat_position(self.actor, b, at), at)
        p = p + (d["p"] - p[0]) * [0.0, 0.0, 1.0]
        x, y, z = self.project(cam, p)
        far = np.linspace(0.0, 1.0, len(at))
        beat = np.mod(at / (b.ahead_sec / 22.0), 1.0)
        dash = np.clip((0.5 - np.abs(beat - 0.5) - 0.20) / 0.05, 0.0, 1.0)
        self._line(x, y, z, np.full(len(at), 1.2 * self.sc), 0.42 * dash * (1.0 - far) ** 0.7,
                   0.4 * np.asarray(glow(b.look)[0]) + 0.5, bodies, b.name, xs, ys, cols)

    def swarm(self, t: float, cam, bodies):
        """Every small body and its trail, drawn together."""
        m = self.m
        xs, ys, cols, dots = [], [], [], m.zeros((self.h, self.w, 3))
        for s, orbits in self.swarms:
            show = float(np.clip((t - s.show_sec) / 1.5, 0.0, 1.0)) if s.show_sec > 0 else 1.0
            if show <= 0.0:
                continue
            count, even = len(orbits["radius"]), 0.0
            if s.real:
                steps, lap = 150, orbits["period"][:, None]
                even = ks.blur(self.actor, t, lap, self.fps)
                laps = s.trail_laps + (1.0 - s.trail_laps) * even
                at = ks.days(self.actor, t) - lap * laps * np.linspace(0.0, 1.0, steps)
            else:
                # Enough steps that the fastest member still draws a smooth curve.
                steps = int(np.clip(48 * s.trail_sec / orbits["period"].min(), 60, 420))
                at = np.linspace(t, t - s.trail_sec, steps)
            p = ks.swarm_paths(self.actor, s, orbits, at)
            if not s.real:
                p = self.seen_from(p, at)
            x, y, z = self.project(cam, p.reshape(-1, 3))
            x, y, z = (a.reshape(count, steps) for a in (x, y, z))
            rgb, back = np.asarray(s.colour), np.linspace(0.0, 1.0, steps)
            near = np.clip(cam["dist"] / np.maximum(z, 0.05), 0.35, 1.8)
            if (s.trail_laps if s.real else s.trail_sec) > 0.0:
                # One long line, broken between members by a point behind the camera.
                cut = [np.concatenate([a, np.full((count, 1), v)], axis=1).ravel()
                       for a, v in ((x, 0.0), (y, 0.0), (z, -1.0))]
                level = 0.30 * s.brightness * show * near * (
                    (1.0 - back) ** 1.7 * (1.0 - even) + 0.2 * even)
                level = np.concatenate([level, np.zeros((count, 1))], axis=1).ravel()
                self._line(*cut, np.full(len(cut[0]), 0.9 * self.sc), level, rgb, bodies,
                           None, xs, ys, cols)
            hx, hy, hz = x[:, 0], y[:, 0], z[:, 0]
            ok = hz > 0.05
            for b in bodies:
                if b["r_px"] > 1.0:
                    ok &= (hz < b["z"]) | (np.hypot(hx - b["x"], hy - b["y"]) > b["r_px"])
            size = 1.15 * max(self.sc, 0.6)
            dots = dots + self.splat(
                m.array(hx[ok].astype(np.float32)), m.array(hy[ok].astype(np.float32)),
                m.array(((0.5 * rgb + 0.5) * (1.5 * s.brightness * show * near[:, :1]
                                              * (1.0 - even)))[ok]
                        .astype(np.float32)), size)
        return self._draw_lines(xs, ys, cols) + dots

    def _draw_lines(self, xs, ys, cols):
        m = self.m
        lines = m.zeros((self.h, self.w, 3))
        for s0 in sorted({a[0] for a in xs}):
            x, y, c = (np.concatenate([a[1] for a in part if a[0] == s0])
                       for part in (xs, ys, cols))
            k = 4 if s0 > 4.0 else 2 if s0 > 2.0 else 1
            w, h = -(-self.w // k), -(-self.h // k)
            part = self.splat(m.array((x / k).astype(np.float32)),
                              m.array((y / k).astype(np.float32)),
                              m.array(c.astype(np.float32)), s0 / k, w, h)
            if k > 1:
                part = _resize_linear(part, h * k, w * k)[: self.h, : self.w]
            lines = lines + part
        return lines

    def lamp_for(self, b, bodies, cam) -> np.ndarray:
        """Planets are lit by the nearest star, turned a little to the viewer."""
        stars = [s for s in bodies if s["kind"] in ("star", "red_giant", "white_dwarf")]
        ax = cam["axes"]
        soft = 0.42 * ax[2] - 0.75 * ax[0] + 0.50 * ax[1]
        if not stars or self.actor.studio_light:
            return b["p"] + 50.0 * soft
        near = min(stars, key=lambda s: float(np.linalg.norm(s["p"] - b["p"])))
        d = near["p"] - b["p"]
        return b["p"] + 50.0 * (d / max(np.linalg.norm(d), 1e-6) + 0.35 * ax[2])

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam = self.camera(t, jitter)
        bodies = self.bodies_at(t, cam)
        img = self.sky if self.actor.backdrop == "galaxy" else self.backdrop(cam)
        if self.actor.backdrop == "milky_way":
            img = img + self.sky
        if self.actor.galaxy:
            img = img + self.disc(cam)
        near, near_clear = 0.0, 1.0
        if self.actor.grid:
            (near, near_clear), (far, far_clear) = self.grid_sheet(t, cam, bodies)
            img = img * far_clear + far
        craft = [b for b in bodies if b["look"] == "voyager"]
        for b in sorted(bodies, key=lambda b: -b["z"]):
            if b["look"] == "voyager":
                continue  # an enlarged marker, drawn last so nothing swallows it
            margin = 6 * b["r_px"] + 40
            if b["z"] <= 1.05 * b["r"] or abs(b["x"] - self.w / 2) > self.w / 2 + margin \
                    or abs(b["y"] - self.h / 2) > self.h / 2 + margin:
                continue
            style = {**b, "name": b["style"]}
            self.lean = ks.axis(self.actor.bodies[b["i"]])
            front = None
            if b["kind"] == "black_hole":
                drawn = self.hole(b, cam, t)
                if drawn is None:
                    continue
                light, cover = drawn
            elif b["kind"] not in ("planet", "point"):
                light, cover = self.star(style, cam, t)
            elif b["look"] == "point":
                d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
                dot = m.exp(-0.5 * d2 / (0.62 * max(b["r_px"], self.sc)) ** 2)[..., None]
                light = dot * m.array((0.45 * shine(self.actor.bodies[b["i"]]) + 0.55).astype(
                    np.float32)) * 1.8 * (1.0 - b["blur"]) * self._show(
                        self.actor.bodies[b["i"]], t)
                cover = 0.0
            elif b["r_px"] < 1.3:
                # Too small for a surface: keep it as a clean dot.
                d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
                dot = m.exp(-0.5 * d2 / (1.05 * self.sc) ** 2)[..., None]
                light, cover = dot * m.array(glow(b["look"])[0]) * b["r_px"], 0.0
            else:
                light, cover = self.planet(style, cam, self.lamp_for(b, bodies, cam),
                                           0.22 * t + 2.2)
                rr = m.sqrt((self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2) / b["r_px"]
                if b["look"] in ("earth", "venus", "neptune", "uranus"):
                    air = m.exp(-m.maximum(rr - 1.0, 0.0) / 0.05)[..., None] * (1.0 - cover)
                    light = light + 0.30 * air * m.array(glow(b["look"])[0])
                if b["look"] == "saturn":
                    rl, rc, facing = self.rings(style, cam)
                    # The far half now, the near half after the planet: never both.
                    back = 1.0 - facing
                    img = img * (1.0 - rc * back) + rl * back
                    front = (rl * facing, rc * facing)
            seen = math.exp(-(b["z"] / cam["reach"]) ** 4)
            if b["look"] != "point":  # points fade by their own light above
                seen *= self._show(self.actor.bodies[b["i"]], t)
            img = img * (1.0 - seen * cover) + seen * light
            if front:
                img = img * (1.0 - front[1]) + front[0]
        if self.belts:
            img = img + self.belt_light(t, cam, bodies)
        lines = self.trails(t, cam, bodies) + self.swarm_light
        hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
        img = img * (1.0 - hide) + lines
        if self.shells:
            img = img + self.shell_light(t, cam, bodies)
        for b in craft:
            img = self.probe(t, cam, b, bodies, img)
        return img * near_clear + near

    def probe(self, t: float, cam, b, bodies, img):
        """The spacecraft, with a small glow that keeps its place when it is tiny."""
        m, show = self.m, self._show(self.actor.bodies[b["i"]], t)
        if b["z"] <= 0.0 or show <= 0.0:
            return img
        small = 1.0 - min(max((b["r_px"] / self.sc - 5.0) / 14.0, 0.0), 1.0)
        if small > 0.0:
            d2 = (self.px - b["x"]) ** 2 + (self.py - b["y"]) ** 2
            dot = m.exp(-0.5 * d2 / (2.3 * self.sc) ** 2) + 0.16 * m.exp(
                -0.5 * d2 / (9.0 * self.sc) ** 2)
            img = img + (1.5 * show * small * dot)[..., None] * m.array([0.70, 1.0, 0.95])
        sun = next((s["p"] for s in bodies if s["kind"] == "star"), np.zeros(3))
        drawn = kp.draw_craft(self, b, cam, sun, 0.35 + 0.035 * t)
        if drawn is None:
            return img
        light, cover = drawn
        return img * (1.0 - show * cover) + show * light

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        if self.other is None:
            return self.picture(t, shutter_sec, seed, dither)
        out, line = None, None
        for r in (self, self.other):
            a, b = (int(round(v * self.h)) for v in r.edges(t))
            if b <= a:
                continue
            img = r.picture(t, shutter_sec, seed, dither)
            if out is None:
                out = np.zeros_like(img)
            out[a:b] = img[a:b]
            line = next((v for v in (a, b) if 0 < v < self.h), line)
        if line is not None:
            half = max(1, int(round(1.5 * self.sc)))
            out[max(line - half, 0):line + half] = (92, 104, 126)
        return out

    def picture(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        if self.actor.galaxy:
            self.bend_galaxy(t, self.camera(t))
        if self.actor.backdrop == "galaxy":
            self.sky = self.galaxy(self.camera(t))
        elif self.actor.backdrop == "milky_way":
            self.sky = draw_band(self, self.camera(t), *self.band, self.actor.milky_way_level)
            self.m.eval(self.sky)
        if self.swarms:
            # Soft hairlines hardly change inside one frame, so draw them once.
            cam = self.camera(t)
            self.swarm_light = self.swarm(t, cam, self.bodies_at(t, cam))
            self.m.eval(self.swarm_light)
        return super().frame(t, shutter_sec, seed, dither)

    def anchors(self, t: float) -> dict[str, Any]:
        out = self.placed_names(t)
        if self.other is not None:
            out.update({f"{k} (second picture)": v
                        for k, v in self.other.placed_names(t).items()})
        return out

    def placed_names(self, t: float) -> dict[str, Any]:
        top, bottom = (v * self.h for v in self.edges(t))
        if bottom - top < 0.02 * self.h:
            return {}
        out = {b["name"]: {
            "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
            "r_px": round(b["r_px"], 4),
            "in_frame": bool(0 <= b["x"] <= self.w and top <= b["y"] <= bottom),
            "label_alpha": 0.0} for b in self.bodies_at(t, self.camera(t)) if b["z"] > b["r"]}
        if self.actor.galaxy:  # its bright core, the part with a clear outline
            cam = self.camera(t)
            x, y, z = (float(v) for v in self.project(cam, np.zeros(3)))
            if z > 1.0:
                out["Milky Way"] = {
                    "u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                    "r_px": round(cam["f"] * rg.CORE_UNITS / z, 4),
                    "in_frame": bool(0 <= x <= self.w and top <= y <= bottom),
                    "label_alpha": 0.0}
        for name, tag in self.tags.items():
            i = min(int(round(t * self.fps)), len(tag["alpha"]) - 1)
            if name in out and tag["alpha"][i] > 0.0:
                out[name].update(label_alpha=round(float(tag["alpha"][i]), 4),
                                 label_side=tag["side"],
                                 tag={"text": tag["text"], "note": tag["note"],
                                      "r_px": round(out[name]["r_px"] * tag["reach"], 3)})
        return out


def render_kit_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path,
                    rt: KerrRaytracerMLX, *, width: int, height: int, fps: int,
                    force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    kr = KitRenderer(spec, actor, width, height, rt)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(kr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": kr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "kit_scene", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
