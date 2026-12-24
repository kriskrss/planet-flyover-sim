"""Draws a torn_star film: a star, its gas, the black hole and the disc.

The star's surface and the black hole come from the well_grid renderer. The gas
is 1 to 3 million particles added as soft light on the GPU. Colours show how hot
the gas is, with the escaping half tinted rose and the returning half gold.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import torn_star as ts
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.star_orbits import curve
from sim_core.well_grid_render import _STAR_SOURCE, DISC_OUT_RG, WellGridRenderer

# Linear colour by temperature, 0 (cool) to 1 (very hot).
HEAT_AT = np.array([0.0, 0.25, 0.45, 0.62, 0.80, 1.0])
BOUND_RGB = np.array([(0.45, 0.04, 0.01), (1.0, 0.17, 0.015), (1.0, 0.40, 0.05),
                      (1.0, 0.68, 0.24), (1.0, 0.90, 0.72), (0.55, 0.72, 1.0)])
FREE_RGB = np.array([(0.30, 0.015, 0.05), (0.85, 0.05, 0.12), (1.0, 0.14, 0.14),
                     (1.0, 0.44, 0.28), (1.0, 0.86, 0.76), (0.60, 0.74, 1.0)])


INFALL_WIND = 1.7   # how far the returning gas winds round as it falls in, illustrative
MARK_PX = 13.0      # the far hole is never drawn smaller than this, at 1080 wide


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class TornStarRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h, self.rt = actor, width, height, rt
        self.base = actor
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.clock = ts.film_clock(actor, self.duration)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        self.star_kernel = m.fast.metal_kernel(
            name="torn_surface", input_names=["p"], output_names=["out"],
            header=_METAL_HEADER, source=_STAR_SOURCE)
        self._setup_gas(int(actor.particle_count))
        dust = np.random.default_rng(23)
        self.speck_at = dust.random((2600, 3))
        self.speck_level = 0.20 + dust.pareto(2.4, 2600).clip(0.0, 4.0) * 0.35
        rng = np.random.default_rng(11)
        d = rng.normal(size=(16000, 3))
        # A faint band of extra stars, so the dark hole has something to bend.
        band = rng.normal(size=(14000, 3)) * [1.0, 1.0, 0.16]
        d = np.concatenate([d, band])
        # A rich star field behind the hole as the film opens.
        start = self.camera(0.0)
        ahead = -start["pos"] / np.linalg.norm(start["pos"])
        rich = ahead + rng.normal(0.0, 0.30, (9000, 3))
        d = np.concatenate([d, rich, rng.normal(size=(22000, 3))])
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = np.concatenate([0.03 + 0.55 * rng.random(16000) ** 9,
                                         0.025 + 0.22 * rng.random(14000) ** 6,
                                         0.05 + 0.45 * rng.random(9000) ** 6,
                                         0.03 + 0.30 * rng.random(22000) ** 8])
        self.far_rgb = np.array([0.82, 0.88, 1.0]) + rng.random((61000, 1)) * [0.2, 0.0, -0.3]

    def _setup_gas(self, count: int) -> None:
        g = self.g = ts.gas(count)
        n = len(g["e"])
        rng = np.random.default_rng(5)
        ball = np.random.default_rng(3).normal(size=(300, 3))
        ball *= (0.95 * ts.STAR_R / np.linalg.norm(ball, axis=1))[:, None]
        ball = np.concatenate([ball, -ball])
        self.probe = (ball, ts._orbits(ball))
        self.days_scale = ts.real_return_days() / ts.return_time(g)
        offset = g["offset"]
        # Gold for gas that returns, rose for gas that leaves, blended at the join.
        self.rose = _smooth(0.5 + (g["e"] - 1.0) / 0.014)
        rr = np.linalg.norm(offset, axis=1) / ts.STAR_R
        # Mottled like the star's surface, so the hand over from it is seamless.
        k = rng.normal(size=(9, 3)) * 2.2
        noise = sum(np.sin(offset @ v + 6.3 * rng.random()) for v in k) / 3.0
        # Threads: texture that varies across the spread of orbit energies but not
        # along it, so it is drawn out into filaments as the gas stretches.
        pos0, vel0 = ts._state_at_break()
        along = pos0 / np.linalg.norm(pos0)
        side = offset - (offset @ along)[:, None] * along
        threads = sum(np.sin(side @ v + 6.3 * rng.random())
                      for v in rng.normal(size=(7, 3)) * 3.6) / math.sqrt(3.5)
        # Clumps along the stream, so its motion can be followed.
        run = offset @ along
        clump = sum(np.sin(run * v + 1.1 * threads + 6.3 * rng.random())
                    for v in (7.0, 13.0, 23.0, 41.0)) / 2.0
        self.grain = np.clip(0.75 + 0.45 * noise, 0.15, 1.8) * np.exp(
            1.45 * threads + 0.45 * clump) * (0.35 + rng.pareto(2.6, n).clip(0.0, 9.0))
        self.heat0 = np.clip(0.50 + 0.14 * noise - 0.10 * rr + 0.04 * rng.standard_normal(n),
                             0.0, 1.0)
        # Where and when each returning particle runs into the stream.
        t_axis, tau_axis = self.clock[0], self.clock[1]
        hit_idx = np.flatnonzero(g["bound"] & (g["hit"] < tau_axis[-1]))
        self.hit_idx = hit_idx
        self.hit_sec = np.interp(g["hit"][hit_idx], tau_axis, t_axis)
        # Position at the moment of each particle's own collision.
        mean = g["n"][hit_idx] * (g["hit"][hit_idx] - g["t_peri"][hit_idx])
        e, a = g["e"][hit_idx], g["a"][hit_idx]
        ecc = ts.kepler(mean - 2.0 * math.pi, e)
        xo, yo = a * (np.cos(ecc) - e), a * np.sqrt(1.0 - e * e) * np.sin(ecc)
        f = np.arctan2(yo, xo)
        ang = g["turn"][hit_idx] * (f + 2.0 * math.pi + e * np.sin(f) - g["g0"][hit_idx])
        c, s = np.cos(ang), np.sin(ang)
        hit_pos = (xo * c - yo * s)[:, None] * g["p"][hit_idx] \
            + (xo * s + yo * c)[:, None] * g["q"][hit_idx]
        # The collision point lies on the narrowed stream, as the gas does.
        line = ts.spine()
        have, at = ts.orbit_energy(line), ts.orbit_energy(g)[hit_idx]
        node = np.clip(np.searchsorted(have, at), 0, len(have) - 1)
        mean = line["n"][node] * (g["hit"][hit_idx] - line["t_peri"][node])
        le, la = line["e"][node], line["a"][node]
        ecc = ts.kepler(mean - 2.0 * math.pi, np.minimum(le, 1.0 - 1e-6))
        xo, yo = la * (np.cos(ecc) - le), la * np.sqrt(np.maximum(1.0 - le * le, 0.0)) * np.sin(ecc)
        f = np.arctan2(yo, xo)
        ang = line["turn"][node] * (f + 2.0 * math.pi + le * np.sin(f) - line["g0"][node])
        c, s = np.cos(ang), np.sin(ang)
        mid = (xo * c - yo * s)[:, None] * line["p"][node] + (xo * s + yo * c)[:, None] * line["q"][node]
        # Only along the orbit's own width: the node is the nearest in energy.
        keep = ts.narrowing(g["hit"][hit_idx])[:, None]
        near = np.linalg.norm(hit_pos - mid, axis=1, keepdims=True) < 40.0
        hit_pos = np.where(near, mid + (hit_pos - mid) * keep, hit_pos)
        self.hit_r = np.hypot(hit_pos[:, 0], hit_pos[:, 1])
        self.hit_phi = np.arctan2(hit_pos[:, 1], hit_pos[:, 0])
        self.hit_z = hit_pos[:, 2]
        lo, hi = ts.DISC_RG
        u = rng.random(len(hit_idx))
        self.disc_r = lo * (hi / lo) ** (u ** 1.15)
        self.disc_z = rng.normal(0.0, 1.0, len(hit_idx)) * 0.018 * self.disc_r
        self.lag = rng.random(len(hit_idx))
        # Spiral lanes make the turning of the disc visible.
        self.disc_lane = 0.30 * np.sin(2.6 * np.log(self.disc_r) * 3.0)
        first = float(np.quantile(self.hit_sec, 0.03)) if len(hit_idx) else 1e9
        early = np.abs(self.hit_sec - first) < 0.5
        self.first_hit_sec = float(first)
        self.flare_at = np.median(hit_pos[early], axis=0) if early.any() else np.zeros(3)

    def specks(self, t: float, shutter: float):
        """Resting dust near the path, streaking by as the view rides with the star."""
        level = float(curve(self.base.speck_keys, t))
        if level <= 1e-3:
            return 0.0
        m = self.m
        half = 2.0 * shutter
        c0, c1 = self.camera(max(t - half, 0.0)), self.camera(min(t + half, self.duration))
        box = 90.0
        p = (self.speck_at - c0["pos"] / box + 0.5) % 1.0 - 0.5
        p = p * box + c0["pos"]
        x0, y0, z0 = self.project(c0, p)
        x1, y1, z1 = self.project(c1, p)
        edge = np.clip(1.0 - np.max(np.abs(p - c0["pos"]), axis=1) / (0.5 * box), 0.0, 1.0)
        seg = np.hypot(x1 - x0, y1 - y0)
        ok = (z0 > 4.0) & (z1 > 4.0) & (seg < 0.5 * self.w) & (np.abs(x0 - self.w / 2) < self.w) \
            & (np.abs(y0 - self.h / 2) < self.h)
        lit = self.speck_level * np.minimum(edge * 3.0, 1.0) * np.clip(26.0 / np.maximum(z0, 1.0),
                                                                   0.0, 2.0)
        i = np.flatnonzero(ok & (lit > 0.02))
        if not len(i):
            return 0.0
        n = np.clip(np.ceil(seg[i] / (0.9 * self.sc)).astype(int), 1, 600)
        k = np.repeat(i, n)
        u = (np.arange(len(k)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / np.repeat(n, n)
        x, y = x0[k] + u * (x1 - x0)[k], y0[k] + u * (y1 - y0)[k]
        amp = level * lit[k] / np.repeat(n, n) ** 0.6
        return self.splat(m.array(x.astype(np.float32)), m.array(y.astype(np.float32)),
                          m.array((amp[:, None] * [1.0, 0.72, 0.45]).astype(np.float32)),
                          1.0 * self.sc)

    # -- camera and time --------------------------------------------------
    def tau(self, t: float) -> float:
        return float(np.interp(t, *self.clock))

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, ts.camera_lookup(self.tau(t)))
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    # -- the gas -------------------------------------------------------------
    def stretch(self, tau: float) -> float:
        """How far the whole star is drawn out into an egg before it breaks."""
        if tau <= ts.T_BREAK:
            r = float(np.linalg.norm(ts.centre(tau)))
            return 0.75 * min(1.0, (ts.R_TIDAL / r) ** 3)
        return 0.75 * math.exp(-(tau - ts.T_BREAK) / 90.0)

    def surface_share(self, tau: float) -> float:
        return float(1.0 - _smooth((tau + 150.0) / 125.0))

    def drawn_out(self, pos, tau: float):
        """The egg shape of the whole star, before its gas pulls apart by itself."""
        q = self.stretch(tau)
        if q > 0.01 and tau < ts.T_BREAK + 400.0:
            c = ts.centre(tau)
            u = c / np.linalg.norm(c)
            rel = pos - c
            along = (rel @ u)[:, None] * u
            pos = c + along * (1.0 + q) + (rel - along) / math.sqrt(1.0 + q)
        return pos

    def star_shape(self, cam, tau: float):
        """Screen centre of the star's gas and the 2x2 stretch of its round image."""
        off, probe = self.probe
        pos = ts.centre(tau) + off if tau <= ts.T_BREAK else ts.stream_positions(probe, tau)[0]
        x, y, _z = self.project(cam, self.drawn_out(pos, tau))
        c = ts.centre(tau)
        _, _, z = self.project(cam, c)
        fit, *_ = np.linalg.lstsq(off, np.stack([x - x.mean(), y - y.mean()], 1), rcond=None)
        w, v = np.linalg.eigh(fit.T @ fit)
        size = cam["f"] / float(z)
        return float(x.mean()), float(y.mean()), \
            (v * np.sqrt(np.maximum(w, 1e-9))) @ v.T / size

    def gas_state(self, t: float):
        """Position, temperature and brightness of every particle at film time t."""
        g = self.g
        tau = self.tau(t)
        c = ts.centre(tau)
        if tau <= ts.T_BREAK:
            pos = c + g["offset"]
            turned = np.zeros(len(g["e"]))
        else:
            pos, turned = ts.stream_positions(g, tau)
        pos = self.drawn_out(pos, tau)
        r = np.sqrt((pos * pos).sum(1))
        # Squeezed and heated at closest pass, then cooling as it spreads.
        near = np.exp(-((r - ts.R_PERI) / 15.0) ** 2) if tau > ts.T_BREAK else 0.0
        spread = _smooth(np.log10(np.maximum(r, 45.0) / 45.0) / 1.5)
        heat = self.heat0 + 0.08 * near - 0.17 * spread
        # The thin returning tail is lifted so it can be followed to the disc.
        level = self.grain * np.where(g["bound"], 1.0 + 0.9 * spread, 1.0)
        sec = self.hit_sec
        live = t > sec
        if live.any():
            i = self.hit_idx[live]
            age = t - sec[live]
            settle = ts.SHOCK_SETTLE_SEC
            w = _smooth(age / settle)
            rf = self.disc_r[live]
            rad = np.exp(np.log(self.hit_r[live]) * (1.0 - w) + np.log(rf) * w)
            spin = float(self.base.disc_turn) * (rf / 10.0) ** -1.5
            run = np.where(age < settle, age * age / (2.0 * settle), age - 0.5 * settle)
            # It winds inward along one spiral, faster the closer it gets.
            phi = self.hit_phi[live] + spin * run + INFALL_WIND * np.log(self.hit_r[live] / rad)
            z = self.hit_z[live] * (1.0 - w) + self.disc_z[live] * w
            pos[i, 0], pos[i, 1], pos[i, 2] = rad * np.cos(phi), rad * np.sin(phi), z
            lane = np.sin(2.0 * (phi - spin * 0.6 * t) + 9.0 * np.log(rf))
            disc_heat = np.clip(0.74 - 0.24 * np.log(rf / 7.0), 0.2, 0.8)
            flash = np.exp(-age / 0.45)
            heat[i] = (1.0 - w) * 0.50 + w * (disc_heat + 0.06 * lane) + 0.25 * flash
            level[i] = np.minimum(self.grain[i], 4.0) * (
                0.55 + 1.2 * flash + w * (0.75 + 0.75 * lane))
        return pos, np.clip(heat, 0.0, 1.0), np.maximum(level, 0.05)

    def colours(self, heat, level, apart):
        rgb = np.empty((len(heat), 3), np.float32)
        for k in range(3):
            gold = np.interp(heat, HEAT_AT, BOUND_RGB[:, k])
            rgb[:, k] = gold + apart * self.rose * (np.interp(heat, HEAT_AT, FREE_RGB[:, k]) - gold)
        rgb *= (level * (0.35 + 1.3 * heat * heat)).astype(np.float32)[:, None]
        return rgb

    def gas_light(self, cam, pos, rgb, hole_z: float, hole_xy, shadow_px: float, share: float):
        m = self.m
        x, y, z = self.project_gpu(cam, m.array(pos.astype(np.float32)))
        # Gas behind the hole has its light bent around it, like the far stars.
        dx, dy = x - hole_xy[0], y - hole_xy[1]
        rho = m.maximum(m.sqrt(dx * dx + dy * dy), 1e-3)
        behind = m.maximum(z - hole_z, 0.0) / (max(hole_z, 1.0) * m.maximum(z, 1.0))
        ein2 = cam["f"] ** 2 * 4.0 * behind
        bent = 0.5 * (rho + m.sqrt(rho * rho + 4.0 * ein2)) / rho
        x, y = hole_xy[0] + dx * bent, hole_xy[1] + dy * bent
        near = m.clip(cam["f"] / m.maximum(z, 1.0) / (30.0 * self.sc), 0.02, 5.0)
        per = 1.6e6 / len(pos)
        amp = float(self.base.gas_gain) * share * per * self.sc ** 2 * near ** 0.45
        hidden = (z > hole_z) & ((x - hole_xy[0]) ** 2 + (y - hole_xy[1]) ** 2 < shadow_px ** 2)
        amp = m.where((z > 1.0) & ~hidden, amp, 0.0)
        # A tightly packed cloud is dimmed so it keeps its colour and texture.
        sx, sy = np.array(x[::400]), np.array(y[::400])
        area = float(np.subtract(*np.percentile(sx, [90, 10]))
                     * np.subtract(*np.percentile(sy, [90, 10]))) / self.sc ** 2
        amp = amp * float(np.clip(abs(area) / 7.0e5, 0.025, 1.0))
        c = m.array(rgb) * amp[:, None]
        fine = self.splat(x, y, c, 0.72 * max(self.sc, 0.65), reach=1)
        k = 6
        w, h = -(-self.w // k), -(-self.h // k)
        soft = self.splat(x / k, y / k, c, 1.3, w, h) / float(k * k)
        wide = self._blur(soft, 4.0)
        glow = _resize_linear(soft * 0.09 + wide * 0.09, h * k, w * k)[: self.h, : self.w]
        # The soft glow must not fill the dark hole.
        d2 = (self.px - hole_xy[0]) ** 2 + (self.py - hole_xy[1]) ** 2
        edge = m.clip((m.sqrt(d2) - 0.86 * shadow_px) / max(0.14 * shadow_px, 1.0), 0.0, 1.0)
        out = fine + glow * (0.06 + 0.94 * edge)[..., None]
        # Thick gas saturates in its own colour instead of turning white.
        peak = out.max(axis=-1, keepdims=True)
        return out / (1.0 + peak / 1.35)

    # -- layers -----------------------------------------------------------
    def backdrop(self, cam):
        """Far stars, bent around the hole as gravity bends their light."""
        m = self.m
        dist = float(np.linalg.norm(cam["pos"]))
        ein2 = 4.0 / dist  # Einstein angle squared for a source far behind
        to_hole = -cam["pos"] / dist
        cosb = np.clip(self.far @ to_hole, -1.0, 1.0)
        beta = np.arccos(cosb)
        side = self.far - cosb[:, None] * to_hole
        side /= np.maximum(np.linalg.norm(side, axis=1, keepdims=True), 1e-9)
        dirs, levels, rgbs = [], [], []
        root = np.sqrt(beta * beta + 4.0 * ein2)
        for sign in (1.0, -1.0):
            theta = 0.5 * (beta + sign * root)
            u = np.maximum(beta / math.sqrt(ein2), 0.08)
            mag = (u * u + 2.0) / (2.0 * u * np.sqrt(u * u + 4.0)) + 0.5 * sign
            d = np.cos(theta)[:, None] * to_hole + np.sin(theta)[:, None] * side
            dirs.append(d)
            levels.append(1.35 * self.far_level * np.clip(mag, 0.0, 5.0)
                          * (np.abs(theta) * dist > math.sqrt(27.0)))
            rgbs.append(self.far_rgb)
        d, level, rgb = np.concatenate(dirs), np.concatenate(levels), np.concatenate(rgbs)
        q = d @ cam["axes"].T
        fz = np.maximum(-q[:, 2], 1e-3)
        ok = (-q[:, 2] > 0.2) & (level > 0.012)
        x = cam["cx"] + cam["f"] * q[ok, 0] / fz[ok]
        y = cam["cy"] - cam["f"] * q[ok, 1] / fz[ok]
        seen = (x > -4) & (x < self.w + 4) & (y > -4) & (y < self.h + 4)
        col = (level[ok][seen, None] * rgb[ok][seen]).astype(np.float32)
        return self.splat(m.array(x[seen].astype(np.float32)), m.array(y[seen].astype(np.float32)),
                          m.array(col), 0.8 * max(self.sc, 0.65)) + m.array([0.0008, 0.0012, 0.0026])

    def surface(self, cam, t: float, tau: float):
        """The whole star, drawn out toward the hole as it nears."""
        m = self.m
        c = ts.centre(tau)
        x, y, z = (float(v) for v in self.project(cam, c))
        if z <= ts.STAR_R * 1.05:
            return None
        r_px = cam["f"] * ts.STAR_R / math.sqrt(z * z - ts.STAR_R ** 2)
        b = {"name": "Sun", "kind": "star", "x": x, "y": y, "r_px": r_px}
        light, cover = self.star(b, cam, t)
        # A tighter corona, so the dark hole behind the star can be seen.
        light = light * (0.55 * self.surface_share(tau) + (1.0 - 0.55 * self.surface_share(tau))
                         * cover)
        # The image follows the shape its own gas has reached, so the sharp
        # surface hands over to the strands without a jump.
        gx, gy, shape = self.star_shape(cam, tau)
        inv = np.linalg.inv(shape)
        rx, ry = self.px - gx, self.py - gy
        sx = m.clip(x + float(inv[0, 0]) * rx + float(inv[0, 1]) * ry - 0.5, 0.0, self.w - 1.001)
        sy = m.clip(y + float(inv[1, 0]) * rx + float(inv[1, 1]) * ry - 0.5, 0.0, self.h - 1.001)
        ix, iy = m.floor(sx).astype(m.int32), m.floor(sy).astype(m.int32)
        fx, fy = (sx - ix)[..., None], (sy - iy)[..., None]

        def warp(img):
            flat = img.reshape(self.h * self.w, img.shape[2])
            at = iy * self.w + ix
            top = m.take(flat, at, axis=0) * (1 - fx) + m.take(flat, at + 1, axis=0) * fx
            low = m.take(flat, at + self.w, axis=0) * (1 - fx) \
                + m.take(flat, at + self.w + 1, axis=0) * fx
            return top * (1 - fy) + low * fy

        return warp(light), warp(cover)

    def disc_level(self, t: float) -> float:
        return float(_smooth((t - self.first_hit_sec - 0.4) / 4.5))

    def flare(self, cam, t: float):
        """A burst of light where the returning gas first hits itself."""
        m = self.m
        age = t - self.first_hit_sec
        if age <= -0.3:
            return 0.0
        level = float(_smooth((age + 0.3) / 0.6)) * math.exp(-max(age - 0.3, 0.0) / 1.3)
        x, y, z = (float(v) for v in self.project(cam, self.flare_at))
        if level < 0.01 or z <= 1.0:
            return 0.0
        size = max(cam["f"] * 14.0 / z, 14.0 * self.sc)
        dx, dy = (self.px - x) / size, (self.py - y) / size
        r2 = dx * dx + dy * dy
        halo = m.exp(-r2) * 1.6 + 0.35 / (1.0 + r2 / 3.0) ** 2
        rays = 0.22 * (m.exp(-m.abs(dx) / 4.0) * m.exp(-0.5 * (dy / 0.07) ** 2)
                      + m.exp(-m.abs(dy) / 3.0) * m.exp(-0.5 * (dx / 0.07) ** 2))
        return level * (halo + rays)[..., None] * m.array([0.70, 0.82, 1.0])

    def mark(self, cam, cz: float, level: float) -> float:
        """Drawn radius of the dark hole: never too small to find before its disc shines."""
        return max(cam["f"] * math.sqrt(27.0) / max(cz, 1.0),
                   MARK_PX * self.sc * (1.0 - level))

    def rim(self, cx: float, cy: float, cz: float, cam, level: float):
        """A faint ring of bent light at the edge of the shadow, brighter than life."""
        m = self.m
        r = self.mark(cam, cz, level) * 1.04
        fade = 1.0 - level
        if fade < 0.01:
            return 0.0
        d = m.sqrt((self.px - cx) ** 2 + (self.py - cy) ** 2) - r
        side = 0.7 + 0.3 * (self.px - cx) / max(r, 1.0)
        line = m.exp(-0.5 * (d / (1.6 * self.sc)) ** 2)
        haze = 0.16 * m.exp(-m.maximum(d, 0.0) / (0.22 * r)) * (d > 0)
        return (fade * (0.32 * line + haze) * m.clip(side, 0.3, 1.0))[..., None] \
            * m.array([1.0, 0.70, 0.42])

    def dark_hole(self, cam, t: float, level: float):
        """(light, coverage) of the hole; its disc shows only as gas arrives."""
        cx, cy, cz = (float(v) for v in self.project(cam, np.zeros(3)))
        if cz <= 2.0:
            return None, cx, cy, cz
        self.actor = self.base.model_copy(update={
            "disk_exposure": max(1e-4, float(self.base.disk_exposure) * level)})
        drawn = self.hole({"r": 2.0, "x": cx, "y": cy, "z": cz, "p": np.zeros(3)}, cam, t)
        self.actor = self.base
        return drawn, cx, cy, cz

    # -- frame ------------------------------------------------------------
    def light(self, t: float, jitter=(0.0, 0.0), state=None):
        m = self.m
        cam = self.camera(t, jitter)
        tau = self.tau(t)
        img = self.backdrop(cam)
        level = self.disc_level(t)
        drawn, cx, cy, cz = self.dark_hole(cam, t, level)
        if drawn is not None:
            light, cover = drawn
            img = img * (1.0 - cover) + light
        if cz > 2.0:
            r = self.mark(cam, cz, level)
            d = m.sqrt((self.px - cx) ** 2 + (self.py - cy) ** 2)
            if level < 0.99 and r > cam["f"] * math.sqrt(27.0) / cz * 1.01:
                img = img * m.clip(d - r + 0.5, 0.0, 1.0)[..., None]
            img = img + self.rim(cx, cy, cz, cam, level)
        share = self.surface_share(tau)
        if share < 0.999:
            pos, rgb = state if state is not None else self.particles(t)
            shadow = self.mark(cam, cz, level)
            img = img + self.gas_light(cam, pos, rgb, cz, (cx, cy), shadow, 1.0 - share)
        if share > 0.001:
            surf = self.surface(cam, t, tau)
            if surf is not None:
                light, cover = surf
                img = img * (1.0 - share * cover) + share * light
        flare = self.flare(cam, t)
        return img + flare * float(curve(self.base.flare_keys, t))

    def particles(self, t: float):
        pos, heat, level = self.gas_state(t)
        # The two halves take on their own colours only as they draw apart.
        apart = float(_smooth((self.tau(t) - 200.0) / 2500.0))
        return pos, self.colours(heat, level, apart)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m = self.m
        count = int(self.base.samples)
        t0 = max(t - 0.5 * shutter_sec, 0.0)
        t1 = min(t + 0.5 * shutter_sec, self.duration)
        # Particle paths are straight enough across one shutter to blend two ends.
        ends = None
        if self.surface_share(self.tau(t1)) < 0.999:
            ends = (self.particles(t0), self.particles(t1))
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            u = (i + 0.5) / count
            state = None
            if ends is not None:
                (p0, c0), (p1, c1) = ends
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
        cam = self.camera(t)
        tau = self.tau(t)
        out = {}
        spots = [("Hole", np.zeros(3), math.sqrt(27.0))]
        if self.surface_share(tau) > 0.3:
            spots.append(("Star", ts.centre(tau), ts.STAR_R))
        for name, p, r in spots:
            x, y, z = (float(v) for v in self.project(cam, p))
            if z <= 1.0:
                continue
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                         "r_px": round(cam["f"] * r / z, 4),
                         "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                         "label_alpha": 0.0}
        return out


def render_torn_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path,
                     rt: KerrRaytracerMLX, *, width: int, height: int, fps: int,
                     force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    tr = TornStarRenderer(spec, actor, width, height, rt)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i, fr in enumerate(frames):
        t = i / fps
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(tr.frame(t, float(actor.shutter) / fps, i + 1, dither)).save(
                path, compress_level=1)
        anchors.append({"frame": i, "t_sec": t, "t_yr": float(fr.get("t_yr", 0.0)),
                        "rate_label": str(fr.get("rate_label", "")),
                        "anchors": tr.anchors(t)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": len(frames),
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "torn_star", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
