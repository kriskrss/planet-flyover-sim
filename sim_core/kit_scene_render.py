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

from sim_core import kit_scene as ks
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _resize_linear,
    require_mlx,
)
from sim_core.sun_voyage_render import TEXTURE, TRAIL_RGB, VoyageRenderer, make_galaxy
from sim_core.well_grid_render import _SHEET_SOURCE, _STAR_SOURCE, DISC_OUT_RG, WellGridRenderer

GALAXY_STARS = 1_200_000
GALAXY_DIST = 1500.0  # the galaxy sits this far behind the scene, a little high
# Glow on the grid and trail colour: linear colour, strength.
GLOW = {"sun": ((1.0, 0.50, 0.12), 3.2), "white_dwarf": ((0.55, 0.75, 1.0), 4.0),
        "red_giant": ((1.0, 0.20, 0.05), 2.6), "black_hole": ((1.0, 0.52, 0.20), 3.0)}


def glow(look: str) -> tuple[tuple[float, float, float], float]:
    return GLOW.get(look) or (TRAIL_RGB[look.title()], 0.65)


class KitRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        m = self.m = require_mlx()
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ks.rig_for(spec, width, height)
        self.where = ks.camera_lookup(actor)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        root = Path(__file__).resolve().parent.parent / "data" / "textures"

        def tex(stem: str) -> np.ndarray:
            img = np.asarray(Image.open(root / f"{stem}.jpg").convert("RGB"), np.float32) / 255
            return np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)

        self.tex = {}
        for b in actor.bodies:
            if ks.kind(b) == "planet":
                img = tex(TEXTURE[b.look.title()])
                if b.look == "earth":
                    cloud = tex("2k_earth_clouds")
                    img = img * (1 - 0.9 * cloud) + 0.9 * cloud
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
        if actor.backdrop == "galaxy":
            self.per_point = 1.5e6 / GALAXY_STARS
            self.g = {k: m.array(v) for k, v in make_galaxy(GALAXY_STARS).items()}

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, self.where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        dist = self.rig.evaluate_spherical(t)[0]
        # On the grid far things sink into the dark, as in the weight ladder.
        reach = 42.0 + 1.9 * dist if self.actor.grid else 1e6
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "reach": reach, "cx": 0.5 * self.w + jitter[0],
                "cy": 0.5 * self.h + jitter[1], "dist": dist}

    def bodies_at(self, t: float, cam) -> list[dict[str, Any]]:
        out = []
        for i, (b, p) in enumerate(zip(self.actor.bodies, ks.positions(self.actor, t))):
            x, y, z = (float(v) for v in self.project(cam, p))
            r = b.radius
            out.append({"name": b.name, "look": b.look, "i": i, "p": p, "x": x, "y": y, "z": z,
                        "r": r, "kind": ks.kind(b),
                        "style": ks.STARS.get(b.look, b.look.title()),
                        "r_px": cam["f"] * r / math.sqrt(max(z * z - r * r, 1e-4 * r * r))
                        if z > r else 0.0})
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

    def trails(self, t: float, cam, bodies):
        m = self.m
        xs, ys, cols = [], [], []
        for b, d in zip(self.actor.bodies, bodies):
            if b.trail_sec <= 0.0:
                continue
            at = np.linspace(t, t - b.trail_sec, 700)
            p = ks.flat_position(self.actor, b, at)
            p = p + (d["p"] - p[0]) * [0.0, 0.0, 1.0]
            x, y, z = self.project(cam, p)
            back = np.linspace(0.0, 1.0, len(at))
            width = np.clip(cam["f"] * 0.045 * b.radius / np.maximum(z, 0.05), 1.2 * self.sc,
                            3.0 * self.sc) * (1.0 - 0.6 * back)
            self._line(x, y, z, width, 0.55 * (1.0 - back) ** 1.6, glow(b.look)[0], bodies,
                       b.name, xs, ys, cols)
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
        near, near_clear = 0.0, 1.0
        if self.actor.grid:
            (near, near_clear), (far, far_clear) = self.grid_sheet(t, cam, bodies)
            img = img * far_clear + far
        for b in sorted(bodies, key=lambda b: -b["z"]):
            margin = 6 * b["r_px"] + 40
            if b["z"] <= 1.05 * b["r"] or abs(b["x"] - self.w / 2) > self.w / 2 + margin \
                    or abs(b["y"] - self.h / 2) > self.h / 2 + margin:
                continue
            style = {**b, "name": b["style"]}
            front = None
            if b["kind"] == "black_hole":
                drawn = self.hole(b, cam, t)
                if drawn is None:
                    continue
                light, cover = drawn
            elif b["kind"] != "planet":
                light, cover = self.star(style, cam, t)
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
                    img = img * (1.0 - rc) + rl
                    front = (rl * facing, rc * facing)
            seen = math.exp(-(b["z"] / cam["reach"]) ** 4)
            img = img * (1.0 - seen * cover) + seen * light
            if front:
                img = img * (1.0 - front[1]) + front[0]
        lines = self.trails(t, cam, bodies)
        hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.6, 0.0, 0.9)
        img = img * (1.0 - hide) + lines
        return img * near_clear + near

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        if self.actor.backdrop == "galaxy":
            self.sky = self.galaxy(self.camera(t))
        return super().frame(t, shutter_sec, seed, dither)

    def anchors(self, t: float) -> dict[str, Any]:
        return {b["name"]: {
            "u": round(b["x"], 3), "v": round(b["y"], 3), "z_cam": round(b["z"], 4),
            "r_px": round(b["r_px"], 4),
            "in_frame": bool(0 <= b["x"] <= self.w and 0 <= b["y"] <= self.h),
            "label_alpha": 0.0} for b in self.bodies_at(t, self.camera(t)) if b["z"] > b["r"]}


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
