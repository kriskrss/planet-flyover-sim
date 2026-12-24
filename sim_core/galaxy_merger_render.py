"""Draws a galaxy_merger film: two particle galaxies, their dust, and the Sun.

Star positions come from the simulation in galaxy_merger. Between snapshots the
renderer keeps integrating the real orbits, so nothing is blended or guessed.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core.galaxy_merger import (
    FADE_MYR,
    FREEZE_MYR,
    GALAXIES,
    M31,
    MW,
    Mover,
    _smooth,
    basis,
    centres,
    film_clock,
    make_particles,
    simulate,
    target_point,
)
from sim_core.kerr_raytracer_mlx import (
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.sun_voyage_render import VoyageRenderer

GOLD = (1.0, 0.66, 0.16)
TEX_R, TEX_A, TEX_EDGE = 420, 1536, 34.0
FAR_KPC = 9.3  # distance at which one star has unit brightness
STAR_PX = 1.0  # softness of a star; sharper ones read as noise


def arm_texture(gal: Any, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Young-star light and dust over (radius, angle), turning as one pattern."""
    from scipy.ndimage import gaussian_filter

    r = (np.arange(TEX_R) + 0.5) / TEX_R * TEX_EDGE
    a = (np.arange(TEX_A) + 0.5) / TEX_A * 2.0 * math.pi
    R, A = np.meshgrid(r, a, indexing="ij")
    turn = np.log(np.maximum(R, 1.2) / 3.4) / math.tan(math.radians(gal.pitch_deg))
    bends = sum(w * np.sin(k * A + R / q + p) for w, k, q, p in (
        (0.075, 3, 0.75, 0.4), (0.055, 7, 0.52, 2.1), (0.045, 13, 0.33, 4.0),
        (0.030, 23, 0.19, 1.2)))
    phase = A + turn + bends
    gap = 2.0 * math.pi / gal.arms

    def arms(shift: float, width: float) -> np.ndarray:
        k = np.round((phase - shift) / gap)
        off = phase - shift - k * gap
        weak = np.where((k.astype(int) % 2) == 1, 0.62, 1.0) if gal.arms == 4 else 1.0
        return np.exp(-0.5 * (off / width) ** 2) * weak

    def noise(fine: float, long: float, s: int) -> np.ndarray:
        """Patches stretched along the arms."""
        n = gaussian_filter(np.random.default_rng(s).normal(size=(512, 1024)),
                            (long, fine), mode="wrap")
        n = (n - n.mean()) / n.std()
        u = (np.log(np.maximum(R, 0.5)) * 110.0) % 512
        w = ((A + 0.8 * turn) / (2.0 * math.pi) * 1024) % 1024
        return n[u.astype(int) % 512, w.astype(int) % 1024]

    wide = 0.20 * 4 / gal.arms ** 0.5 / 2.0
    patch = np.clip(0.75 + 0.42 * noise(5.0, 4.0, seed + 1), 0.08, 2.4)
    clump = np.clip(noise(2.6, 2.2, seed + 2) - 1.15, 0.0, 2.2)
    inner = _smooth((R - 0.55 * gal.scale) / (0.9 * gal.scale))
    light = inner * (arms(0.35, wide) * patch * (1.0 + 1.5 * clump)
                     + (0.10 + 0.22 * _smooth((R / gal.edge - 0.55) / 0.35)) * patch
                     + 0.55 * arms(0.35 + 0.5 * gap, 0.6 * wide) * np.clip(patch - 0.8, 0, 1))
    feather = np.clip(0.55 + 0.75 * noise(3.0, 9.0, seed + 3), 0.0, 2.6)
    dust = _smooth((R - 0.35 * gal.scale) / (0.5 * gal.scale)) * (
        1.25 * arms(0.35 - 0.62 * wide, 0.42 * wide) * (0.45 + 0.55 * feather) + 0.20 * feather)
    if gal is M31:
        # Andromeda's best known feature is a bright ring about 10 kpc out.
        ring = np.exp(-0.5 * ((R - 10.6 - 0.7 * np.sin(A)) / 1.0) ** 2)
        light += 0.75 * ring * patch * (1.0 + clump)
        dust += 0.65 * np.exp(-0.5 * ((R - 9.7 - 0.7 * np.sin(A)) / 0.8) ** 2) * feather
    return light.astype(np.float32), dust.astype(np.float32)


class MergerRenderer(VoyageRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int, cache: Path) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.table = film_clock(actor, self.duration)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        self.cache = cache
        self.run = simulate(actor, self.duration, cache)
        self.mover = Mover({"t": self.run["piece_t"], "x": self.run["piece_x"],
                            "gm": self.run["piece_gm"]})
        self.snaps = {float(p.stem.split("_")[1]): p for p in cache.glob("stars_*.npy")}
        self._dress(int(actor.star_count))
        self.now, self.x, self.v = None, None, None
        rng = np.random.default_rng(7)
        d = rng.normal(size=(7000, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.02 + 0.16 * rng.random(7000) ** 8

    # -- light of each star -------------------------------------------------
    def _dress(self, count: int) -> None:
        m = self.m
        pack = make_particles(count)
        self.spans, n = pack["spans"], len(pack["pos"])
        self.parent = m.array(pack["parent"])
        self.per_point = 1.5e6 / count
        rng = np.random.default_rng(12)
        old, young = np.zeros((n, 3), np.float32), np.zeros((n, 3), np.float32)
        dust = np.zeros(n, np.float32)
        for name, (a, b) in self.spans.items():
            k, is_m31 = b - a, name.startswith("m31")
            if name.endswith("dust"):
                dust[a:b] = rng.gamma(0.8, 1.25, k)
                continue
            tint = (0.8 + 0.4 * rng.random((k, 1)))
            if name.endswith("bulge"):
                old[a:b] = np.array([1.0, 0.70, 0.38]) * tint * 0.85
                continue
            warm = np.array([1.0, 0.69, 0.40]) if is_m31 else np.array([1.0, 0.75, 0.48])
            lum = (0.20 + rng.pareto(1.75, k).clip(0.0, 60.0))[:, None]
            # Faint outskirts are drawn brighter than life, so the tails show.
            reach = np.linalg.norm(pack["pos"][a:b], axis=1) / (2.8 * GALAXIES[is_m31].scale)
            lum = lum * (1.0 + np.minimum(reach, 1.9)[:, None] ** 2)
            old[a:b] = warm * tint * lum * 0.27
            blue = np.where(rng.random((k, 1)) < 0.30, [0.62, 0.76, 1.0], [0.34, 0.54, 1.0])
            young[a:b] = blue * tint * lum * 1.7
            pink = rng.random(k) < 0.030
            young[a:b][pink] = np.array([1.0, 0.18, 0.34]) * lum[pink] * 3.0
        self.old, self.young, self.dust = m.array(old), m.array(young), m.array(dust)
        self.star_index = m.array(np.concatenate([np.arange(*v) for k, v in self.spans.items()
                                                  if not k.endswith("dust")]).astype(np.int32))
        self.dust_index = m.array(np.concatenate([np.arange(*v) for k, v in self.spans.items()
                                                  if k.endswith("dust")]).astype(np.int32))
        texs = [arm_texture(g, 40 + 10 * i) for i, g in enumerate((MW, M31))]
        self.tex_light = m.array(np.stack([t[0] for t in texs]).reshape(-1))
        self.tex_dust = m.array(np.stack([t[1] for t in texs]).reshape(-1))
        self.is_dust = m.array(np.isin(np.arange(n), np.asarray(self.dust_index)))
        self.axes = m.array(np.stack([basis(g) for g in GALAXIES]).astype(np.float32))
        frozen = np.load(self.snaps[FREEZE_MYR]).astype(np.float32)[:, :3]
        self.frozen = self._pattern(m.array(frozen), FREEZE_MYR)
        m.eval(self.frozen)

    def _pattern(self, x, star: float):
        """Pattern light (or dust) at each particle, from its place in its own disc."""
        m = self.m
        e = self.axes[self.parent]
        q = (e @ x[:, :, None])[:, :, 0]
        r = m.sqrt(q[:, 0] ** 2 + q[:, 1] ** 2)
        speed = m.array(np.array([g.pattern for g in GALAXIES], np.float32))[self.parent]
        ang = m.arctan2(q[:, 1], q[:, 0]) - m.remainder(speed * star, 2.0 * math.pi)
        i = m.minimum((r / TEX_EDGE * TEX_R).astype(m.int32), TEX_R - 1)
        j = m.floor(m.remainder(ang / (2.0 * math.pi), 1.0) * TEX_A).astype(m.int32) % TEX_A
        k = self.parent.astype(m.int32) * (TEX_R * TEX_A) + i * TEX_A + j
        return m.where(self.is_dust, self.tex_dust[k], self.tex_light[k])

    def star_time(self, t: float) -> float:
        return float(np.interp(t, self.table["t"], self.table["star"]))

    def clock(self, t: float) -> float:
        return float(np.interp(t, self.table["t"], self.table["clock"]))

    def advance(self, star: float) -> None:
        """Bring every star to this moment by integrating its orbit."""
        m = self.m
        base = max((s for s in self.snaps if s <= star), default=min(self.snaps))
        if self.now is None or star < self.now or base > self.now + 1e-6 and star - self.now > 60.0:
            raw = np.load(self.snaps[base]).astype(np.float32)
            self.x, self.v, self.now = m.array(raw[:, :3]), m.array(raw[:, 3:]), base
        self.x, self.v = self.mover.move(self.x, self.v, self.parent, self.now, star)
        self.now = star

    # -- camera -------------------------------------------------------------
    def sun_at(self, t: float) -> np.ndarray:
        s = self.star_time(t)
        rel = np.array([np.interp(s, self.run["sun_t"], self.run["sun_x"][:, k])
                        for k in range(3)])
        return centres(self.clock(t))[0] + rel

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        def where(name: str, at: float) -> np.ndarray:
            return target_point(name, self.clock(at), self.sun_at(at))

        pos, _aim, right, up, back = self.rig.evaluate_full(t, where)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    def flux(self, z, near: float):
        m = self.m
        return m.where(z > 0.05, m.minimum((FAR_KPC / m.maximum(z, 0.05)) ** 2, near), 0.0)

    def _clear(self, z, dist: float):
        """Stars drifting past the lens fade out, so they do not streak."""
        lo, hi = max(1.0, 0.12 * dist), max(6.0, 0.40 * dist)
        q = self.m.clip((z - lo) / (hi - lo), 0.0, 1.0)
        return q * q * (3.0 - 2.0 * q)

    def layers(self, cam, x, rgb, dust):
        """Glow of unresolved stars, and the dust that dims it."""
        m = self.m
        k = 4
        w, h = -(-self.w // k), -(-self.h // k)
        size = self.sc ** 2 * self.per_point
        part = self.star_index[::4]
        u, v, z = self.project_gpu(cam, x[part])
        # Single bright stars stay sharp points; only the crowd glows.
        soft = m.minimum(rgb[part], 1.6)
        near = m.clip((z - 5.0) / 11.0, 0.0, 1.0) ** 2
        glow = self.splat(u / k, v / k, soft * (
            self.flux(z, 40.0) * near * 0.0175 * size)[:, None], 1.3, w, h)
        u, v, z = self.project_gpu(cam, x[self.dust_index])
        tau = self.splat(u / (k / 2), v / (k / 2), (dust[self.dust_index] * self.flux(z, 40.0)
                         * self._clear(z, cam["dist"]) * 0.060 * size)[:, None], 1.3, 2 * w, 2 * h)
        return (_resize_linear(self._blur(glow, 1.8), h * k, w * k)[: self.h, : self.w],
                _resize_linear(self._blur(tau, 1.0), h * k, w * k)[: self.h, : self.w])

    def points(self, cam, stars, stars_rgb):
        m = self.m
        x, y, z = self.project_gpu(cam, stars)
        size = self.sc * self.sc * self.per_point ** 0.75
        # STAR_PX wide, with the same total light as a 0.62 pixel point.
        img = self.splat(x, y, stars_rgb * (self.flux(z, 6.0) * 0.29 * size
                                            * (0.62 / STAR_PX) ** 2)[:, None],
                         STAR_PX * max(self.sc, 0.6), reach=1)
        q = self.far @ cam["axes"].T
        fz = np.maximum(-q[:, 2], 1e-3)
        level = np.where(-q[:, 2] > 0.05, self.far_level, 0.0)
        fx, fy = cam["cx"] + cam["f"] * q[:, 0] / fz, cam["cy"] - cam["f"] * q[:, 1] / fz
        return img, self.splat(
            m.array(fx.astype(np.float32)), m.array(fy.astype(np.float32)),
            m.array((level[:, None] * [0.8, 0.88, 1.0]).astype(np.float32)), 0.8 * self.sc)

    # -- the Sun --------------------------------------------------------------
    def sun_lines(self, t: float, cam) -> dict:
        """The Sun's own path about the galaxy's centre, bright to faint."""
        s = self.star_time(t)
        long = float(np.interp(t, *zip(*self.actor.trail_keys)))
        q = np.arange(s, max(s - long, float(self.run["sun_t"][0])), -1.0)
        if len(q) < 3:
            return {}
        rel = np.stack([np.interp(q, self.run["sun_t"], self.run["sun_x"][:, k])
                        for k in range(3)], 1)
        # Drawn around the Milky Way's core; once the cores join, around the
        # shared centre, so the core's own last wobbles do not show in the path.
        joined = float(_smooth((s - 5900.0) / 400.0))
        home = centres(self.clock(t))[0] * (1.0 - joined)
        if joined > 0.0:
            home = home + centres(np.maximum(q, 0.0))[:, 0] * joined
        x, y, z = self.project(cam, rel + home)
        back = (s - q) / long
        level = np.maximum(1.0 - back, 0.0) ** 1.2 * 1.15
        width = np.full(len(q), 1.5 * self.sc) * (1.0 - 0.45 * back)
        xs, ys, cols = [], [], []
        self._line(x, y, z, width, level, GOLD, [], "", xs, ys, cols)
        return {k: (np.concatenate([a[1] for a in xs if a[0] == k]),
                    np.concatenate([a[1] for a in ys if a[0] == k]),
                    np.concatenate([a[1] for a in cols if a[0] == k]))
                for k in {a[0] for a in xs}}

    def sun_mark(self, t: float, cam):
        m = self.m
        x, y, z = (float(v) for v in self.project(cam, self.sun_at(t)))
        if z < 0.1:
            return 0.0
        dx, dy = (self.px - x) / self.sc, (self.py - y) / self.sc
        d2 = dx * dx + dy * dy
        size = float(np.interp(t, *zip(*self.actor.sun_keys)))
        core = 5.0 * m.exp(-0.5 * d2 / (4.2 * size) ** 2)
        halo = 0.55 * m.exp(-m.sqrt(d2 + 1.0) / (10.0 * size))
        flare = 0.55 * m.exp(-m.abs(dx) / (24.0 * size)) * m.exp(-0.5 * (dy / 1.3) ** 2)
        return (core[..., None] * m.array([1.0, 0.80, 0.42])
                + (halo + flare)[..., None] * m.array(GOLD))

    # -- frame ----------------------------------------------------------------
    def colours(self, star: float):
        """Star colours now: arms while the discs are calm, then slow ageing."""
        kept = float(_smooth((star - FREEZE_MYR) / FADE_MYR))
        pat = self.frozen * kept
        if kept < 1.0:
            pat = pat + self._pattern(self.x, star) * (1.0 - kept)
        calm = 1.0 - float(_smooth((star - 4500.0) / 2300.0))
        young = 0.10 + 0.90 * calm
        # Once orbits scramble, a star's kept light evens out.
        level = pat * (0.35 + 0.65 * calm) + 0.30 * (1.0 - calm)
        rgb = self.old * (1.0 + 0.25 * (1.0 - calm)) + self.young * (level * young)[:, None]
        dusty = 1.0 - 0.88 * float(_smooth((star - 4000.0) / 2300.0))
        return rgb, self.dust * pat * dusty

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.actor.samples)
        star = self.star_time(t)
        self.advance(star)
        rgb, dust = self.colours(star)
        home = centres(self.clock(t))
        x = self.x + m.array(home.astype(np.float32))[self.parent]
        cam = self.camera(t)
        glow, tau = self.layers(cam, x, rgb, dust)
        dim = m.exp(-tau * m.array([0.80, 1.05, 1.35]))
        u, w, z = self.project_gpu(cam, x[self.star_index])
        ok = np.array((z > 0.05) & (u > -60) & (u < self.w + 60) & (w > -60) & (w < self.h + 60))
        near = self.star_index[m.array(np.flatnonzero(ok).astype(np.int32))]
        x0, v0, rgb0, par0 = self.x[near], self.v[near], rgb[near], self.parent[near]
        fade = self._clear(z, cam["dist"])[m.array(np.flatnonzero(ok).astype(np.int32))]
        floor = 0.35 * (1.0 - float(_smooth((cam["dist"] - 25.0) / 20.0)))
        rgb0 = rgb0 * (floor + (1.0 - floor) * fade)[:, None]
        m.eval(x0, v0, rgb0, glow, dim)
        bright = float(np.interp(t, *zip(*self.actor.exposure_keys)))
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            cam = self.camera(at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5))
            here = m.array(centres(self.clock(at)).astype(np.float32))[par0]
            stars, sky = self.points(cam, x0 + v0 * (self.star_time(at) - star) + here, rgb0)
            img = (stars + glow) * dim * bright
            # Roll off the bright cores so they keep their colour.
            img = img / (1.0 + img.max(axis=-1, keepdims=True) / 1.1)
            grey = img.mean(axis=-1, keepdims=True)
            img = m.maximum(grey + (img - grey) * float(self.actor.colour), 0.0) + sky * dim
            lines = m.zeros_like(img)
            for s0, (lx, ly, c) in self.sun_lines(at, cam).items():
                lines = lines + self.splat(m.array(lx.astype(np.float32)),
                                           m.array(ly.astype(np.float32)),
                                           m.array(c.astype(np.float32)), s0)
            hide = m.clip(lines.max(axis=-1, keepdims=True) * 1.4, 0.0, 0.85)
            img = img * (1.0 - hide) + lines + self.sun_mark(at, cam)
            total = total + m.minimum(img, 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        out = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(out)
        return np.array(out, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}
        c = centres(self.clock(t))
        for name, p, r in (("Sun", self.sun_at(t), 0.05), ("Milky Way", c[0], MW.edge),
                           ("Andromeda", c[1], M31.edge)):
            x, y, z = (float(v) for v in self.project(cam, p))
            if z < 0.1:
                continue
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                         "r_px": round(cam["f"] * r / z, 4),
                         "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                         "label_alpha": 0.0}
        return out


def render_merger_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                       width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    mr = MergerRenderer(spec, actor, width, height, out / "galaxy_sim")
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(mr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": mr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "galaxy_merger", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
