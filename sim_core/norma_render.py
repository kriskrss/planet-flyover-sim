"""Draws a gas_stripping film: a spiral loses its gas among the Norma Cluster's galaxies."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Any

import numpy as np
from PIL import Image

from sim_core import norma as nm
from sim_core.galaxy_merger_render import TEX_A, TEX_EDGE, TEX_R, arm_texture
from sim_core.kerr_raytracer_mlx import (
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    _resize_linear,
    require_mlx,
)
from sim_core.sun_voyage_render import VoyageRenderer, make_galaxy
from sim_core.trojans_render import TrojanRenderer

GOLD = np.array([1.0, 0.62, 0.29])
GRAINS = 40000
CLOSE = ((8, GRAINS, 42.0), (60, 3000, 9.0), (900, 240, 0.0))     # how many, dots each, drawn pixels
GIANT_R = 82.0


class NormaRenderer(VoyageRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        rng = np.random.default_rng(5)
        self.gas = nm.Gas()
        self._dress_spiral(rng)
        self._dress_crowd(rng)
        d = rng.normal(size=(5200, 3))
        self.far = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_rgb = (0.012 + 0.16 * rng.random(5200) ** 9)[:, None] * np.where(
            rng.random((5200, 1)) < 0.5, [1.0, 0.78, 0.55], [0.6, 0.75, 1.0])
        self.specks = rng.random((3600, 3))
        self.now: dict[str, Any] = {}

    # -- things that never change -----------------------------------------
    def _dress_spiral(self, rng) -> None:
        m, n = self.m, int(self.actor.star_count)
        r = rng.gamma(2.0, nm.SCALE, 2 * n)
        r = r[r < nm.EDGE * (0.80 + 0.2 * rng.random(len(r)))]
        core = int(0.09 * n)
        r = r[: n - core]
        z = rng.laplace(0.0, 0.17, len(r))
        b = rng.normal(size=(core, 3))
        b = b / np.linalg.norm(b, axis=1, keepdims=True) * (0.75 * rng.gamma(1.5, 0.7, core))[:, None]
        rr = np.concatenate([r, np.hypot(b[:, 0], b[:, 1])])
        zz = np.concatenate([z, 0.75 * b[:, 2]])
        a = rng.uniform(-math.pi, math.pi, len(rr))
        mix = rng.permutation(len(rr))
        rr, zz, a = rr[mix], zz[mix], a[mix]
        bulge = (np.arange(len(rr)) >= len(r))[mix]
        lum = np.where(bulge, 1.0, 0.25 + rng.pareto(1.8, len(rr)).clip(0, 40.0))[:, None]
        tint = 0.8 + 0.4 * rng.random((len(rr), 1))
        old = GOLD * tint * np.where(bulge[:, None], 0.9, 0.50 * lum)
        blue = np.where(rng.random((len(rr), 1)) < 0.3, [0.60, 0.76, 1.0], [0.30, 0.52, 1.0])
        blue[rng.random(len(rr)) < 0.03] = [2.4, 0.42, 0.85]
        young = blue * tint * lum * np.where(bulge[:, None], 0.0, 1.0)
        f = lambda v: m.array(np.asarray(v, np.float32))  # noqa: E731
        self.s_r, self.s_z, self.s_a = f(rr), f(zz), f(a)
        self.s_om, self.s_old, self.s_young = f(nm.turn_rate(rr)), f(old), f(young)
        look = NS(pitch_deg=nm.PITCH, arms=nm.ARMS, scale=nm.SCALE, edge=nm.EDGE)
        self.tex_edge = 0.5 * TEX_EDGE                  # finer arms for a smaller galaxy
        light, dust = arm_texture(NS(pitch_deg=nm.PITCH, arms=nm.ARMS, scale=2 * look.scale,
                                     edge=2 * look.edge), 60)
        self.tex_light, self.tex_dust = f(light.reshape(-1)), f(dust.reshape(-1))
        g = self.gas
        clouds = g.n_gas // 76 + 1
        lum = np.exp(rng.normal(-1.25, 1.55, clouds)).clip(0.0, 14.0)[np.arange(g.n_gas) // 76]
        dense = np.clip(1.0 - 0.75 * np.log(g.thin[: g.n_gas] / 0.55), 0.0, 1.0)[:, None]
        rgb = dense * np.array([1.0, 0.24, 0.50]) + (1 - dense) * np.array([0.22, 0.42, 1.0])
        self.g_rgb = f(rgb * lum[:, None])
        self.g_dust = f(np.exp(rng.normal(-0.5, 1.0, g.n_gas)))
        big = np.exp(rng.normal(0.0, 0.8, g.site.max() + 1))[g.site]
        self.n_lum = f(big * np.exp(rng.normal(-0.3, 0.9, g.n_new)))
        self.bins = np.linspace(0.0, 13.5, 28)
        self.r0 = g.r0[: g.n_gas]
        self.r0_all = np.maximum(np.histogram(self.r0, self.bins)[0], 1)

    def _dress_crowd(self, rng) -> None:
        def ball():
            p = rng.normal(size=(GRAINS, 3))
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            return p * np.minimum(0.22 * rng.gamma(0.85, 1.0, GRAINS), 1.5)[:, None] * [1.0, 0.86, 0.72]

        def plate():
            r = np.minimum(rng.gamma(2.0, 0.21, GRAINS), 1.3)
            a = rng.uniform(0, 2 * math.pi, GRAINS)
            p = np.stack([r * np.cos(a), r * np.sin(a), rng.laplace(0, 0.03, GRAINS)], 1)
            k = GRAINS // 3
            p[:k] = ball()[:k] * 0.5
            return p[rng.permutation(GRAINS)]

        gal = make_galaxy(160000)
        pick = rng.choice(len(gal["stars"]), GRAINS, replace=False)
        spin = gal["stars"][pick] / 760.0
        tone = lambda c: c * np.exp(rng.normal(-0.2, 0.6, (GRAINS, 1)))  # noqa: E731
        self.shape = [ball(), plate(), spin]
        self.tone = [tone(np.array([1.0, 0.56, 0.24])), tone(np.array([1.0, 0.64, 0.32])),
                     np.clip(gal["stars_rgb"][pick], 0.0, 2.4)]
        c = nm.crowd()
        n = len(c["r"])
        self.turned = np.linalg.qr(rng.normal(size=(n + 1 + nm.DIVERS, 3, 3)))[0]
        self.kind = np.concatenate([[0], c["kind"], np.full(nm.DIVERS, 1)])
        self.radius = np.concatenate([[GIANT_R], c["r"], np.full(nm.DIVERS, 12.0)])
        self.gain = np.concatenate([[1.25], 0.75 + 0.35 * rng.random(n), np.full(nm.DIVERS, 0.9)])
        self.hue = 0.88 + 0.24 * rng.random((n + 1 + nm.DIVERS, 3))

    # -- where things are ---------------------------------------------------
    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, nm.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1],
                "dist": self.rig.evaluate_spherical(t)[0]}

    @staticmethod
    def bigger(t: float) -> float:
        """In the wide view galaxies are drawn larger than life, or they would be dots."""
        return 1.0 + 1.1 * float(nm._s((t - 27.2) / 4.0))

    _dots, line = TrojanRenderer._dots, TrojanRenderer.line

    def _look(self, tex, x, y, when: float):
        """Arm pattern at places in the disc; the pattern turns as one."""
        m = self.m
        r = m.sqrt(x * x + y * y)
        ang = m.arctan2(y, x) - (nm.PATTERN * when) % (2 * math.pi)
        i = m.minimum((r / self.tex_edge * TEX_R).astype(m.int32), TEX_R - 1)
        j = m.floor(m.remainder(ang / (2 * math.pi), 1.0) * TEX_A).astype(m.int32) % TEX_A
        return tex[i * TEX_A + j]

    # -- one frame's worth of light -----------------------------------------
    def prepare(self, t: float) -> None:
        """Everything that is the same across one frame's shutter."""
        m, when = self.m, float(nm.clock(t))
        cam = self.camera(t)
        home, speed = nm.spiral(when), nm.spiral_speed(when)
        size = self.bigger(t)
        r_px = cam["f"] * nm.EDGE * size / max(float(np.linalg.norm(home - cam["pos"])), 1.0)
        skip = 1 if r_px > 110 * self.sc else 3 if r_px > 40 * self.sc else 10
        axes = m.array(nm.DISC_AXES.astype(np.float32))
        gas_x, gas_v, born = self.gas.to(when)
        g = self.gas
        wind = nm.DISC_AXES @ -speed
        u = m.array((wind / np.linalg.norm(wind)).astype(np.float32))
        behind = gas_x @ u
        # Blue stars are only made where gas is left, so the disc reddens from the outside in.
        height = np.abs(np.array(gas_x[: g.n_gas, 2]))
        held = np.histogram(self.r0[height < 1.6], self.bins)[0] / self.r0_all
        mids = 0.5 * (self.bins[1:] + self.bins[:-1])
        ageing = float(1.0 - nm._s((when - 160.0) / 420.0))
        left = m.array(np.interp((np.arange(256) + 0.5) / 256 * 13.5, mids, held ** 1.6 * ageing).astype(np.float32))
        r, a, z = self.s_r[::skip], self.s_a[::skip] + self.s_om[::skip] * when, self.s_z[::skip]
        x, y = r * m.cos(a), r * m.sin(a)
        still = left[m.minimum((r / 13.5 * 256).astype(m.int32), 255)]
        arms = self._look(self.tex_light, x, y, when)
        old = 1.0 + 0.55 * (1.0 - still) * 0.6
        rgb = self.s_old[::skip] * old[:, None] + self.s_young[::skip] * (3.1 * arms * still)[:, None]
        stars = m.stack([x, y, z], 1) @ axes
        # Gas: calm and faint in the disc, glowing once torn out, then thinning away.
        gx, gb = gas_x[: g.n_gas: skip], behind[: g.n_gas: skip]
        out = m.clip((m.abs(gx[:, 2]) - 0.5) / 2.2, 0.0, 1.0)
        fade = m.exp(-m.maximum(gb, 0.0) / 62.0) * m.clip((118.0 - gb) / 45.0, 0.0, 1.0)
        gone = float(1.0 - nm._s((when - 190.0) / 200.0))
        lit = (0.10 * self._look(self.tex_light, gx[:, 0], gx[:, 1], when) * (1.0 - out)
               + out * (0.45 + 0.75 * m.clip(gb / 24.0, 0, 1)) * fade) * gone
        g_rgb = self.g_rgb[::skip] * lit[:, None]
        dust = self.g_dust[::skip] * gone * (
            (1.0 - out) * self._look(self.tex_dust, gx[:, 0], gx[:, 1], when)
            + 0.55 * out * m.clip((9.0 - gb) / 7.0, 0.0, 1.0))
        # New stars: a pink flash of lit gas, then blue, fading as the bright ones die.
        age = when - born[g.n_gas:]
        up = m.clip(age / 2.5, 0.0, 1.0) * (1.0 + m.maximum(age, 0.0) / 14.0) ** -1.0
        pink = m.clip(1.0 - age / 9.0, 0.0, 1.0)[:, None]
        sparks = (self.n_lum * up)[:, None] * (
            m.array([0.50, 0.74, 1.0]) + pink * m.array([0.9, -0.25, 0.0]))
        self.now = {
            "when": when, "home": home, "size": size, "skip": skip,
            "stars": (stars, rgb, 0.25 * skip * 4.2e5 / int(self.actor.star_count)),
            "gas": (gx @ axes, gas_v[: g.n_gas: skip] @ axes, g_rgb, dust, skip),
            "sparks": (gas_x[g.n_gas:] @ axes, gas_v[g.n_gas:] @ axes, sparks)}
        self.now["divers"] = self._divers(when) if t > 26.5 else []
        c = nm.crowd_at(when)
        d = nm._at(nm.divers()["p"], when)[0]
        self.now["crowd"] = np.concatenate([np.zeros((1, 3)), c, d])
        m.eval(stars, rgb, *self.now["gas"][:4], *self.now["sparks"])

    def _divers(self, when: float) -> list[tuple]:
        """The other spirals: the same simulation, turned to face the way each one flies."""
        m, g, out = self.m, self.gas, []
        info = nm.divers()
        if max(g.keep) < int((g.STOP - g.BEGIN) / g.DT):
            g.to(g.STOP)
            g.to(when)
        ahead = nm.DISC_AXES @ nm.spiral_speed(20.0)
        ahead /= np.linalg.norm(ahead)
        p, v = nm._at(info["p"], when)
        gap = int(g.EVERY / g.DT)
        for i in range(nm.DIVERS):
            local = when - info["close"][i]
            if not -60.0 < local < 330.0:
                continue
            k = (local - g.BEGIN) / g.DT
            k0 = int(k // gap) * gap
            f = (k - k0) / gap
            a, b = g.keep[k0], g.keep.get(k0 + gap, g.keep[k0])
            x = a[0][: g.n_gas: 16] * (1 - f) + b[0][: g.n_gas: 16] * f
            go = v[i] / np.linalg.norm(v[i])
            turn = _face(ahead, go, info["spin"][i])
            back = -(x @ m.array(ahead.astype(np.float32)))
            lit = m.clip((m.abs(x[:, 2]) - 0.5) / 2.2, 0.0, 1.0) * m.exp(-m.maximum(back, 0) / 62.0) \
                * m.clip((118.0 - back) / 45.0, 0, 1) + 0.05 * (m.abs(x[:, 2]) < 0.8)
            lit = lit * float(1.0 - nm._s((local - 130.0) / 190.0)) * float(nm._s((local + 60.0) / 40.0))
            out.append((p[i], x @ m.array(turn.T.astype(np.float32)), self.g_rgb[::16] * lit[:, None]))
        return out

    # -- drawing --------------------------------------------------------------
    def _cast(self, cam, p, at, size: float):
        return self.project_gpu(cam, p * size + self.m.array(at.astype(np.float32)))

    def _flux(self, cam, z, unit: float, size: float = 1.0):
        """Same brightness per patch of sky at any distance: closer means more pixels."""
        m = self.m
        e = m.minimum((cam["f"] * size / m.maximum(z, 1.0)) ** 2, (110.0 * self.sc) ** 2) * unit
        return m.where(z > 2.0, e, 0.0)

    def smooth(self, cam):
        """Glow of gas and crowded stars, and dust, at a quarter and half size."""
        m, now, k = self.m, self.now, 4
        w, h = -(-self.w // k), -(-self.h // k)
        size, home = now["size"], now["home"]
        gx, _gv, g_rgb, dust, skip = now["gas"]
        u, v, z = self._cast(cam, gx, home, size)
        glow = self.splat(u / k, v / k, g_rgb * (self._flux(cam, z, 1.7e-6 * skip, size))[:, None], 1.5, w, h)
        tau = self.splat(u / 2, v / 2, (dust * self._flux(cam, z, 2.2e-5 * skip, size))[:, None], 1.3,
                         2 * w, 2 * h)
        x, rgb, unit = now["stars"]
        u, v, z = self._cast(cam, x[::3], home, size)
        glow = glow + self.splat(u / k, v / k, m.minimum(rgb[::3], 2.0) * self._flux(
            cam, z, 3.0e-6 * unit, size)[:, None], 1.5, w, h)
        x, _v, rgb = now["sparks"]
        u, v, z = self._cast(cam, x, home, size)
        glow = glow + self.splat(u / k, v / k, rgb * self._flux(cam, z, 3.0e-5, size)[:, None], 1.6, w, h)
        for at, x, rgb in now["divers"]:
            u, v, z = self._cast(cam, x, at, 1.25 * size)
            glow = glow + self.splat(u / k, v / k, rgb * self._flux(cam, z, 0.8e-4, size)[:, None], 1.2, w, h)
        up = lambda a: _resize_linear(a, h * k, w * k)[: self.h, : self.w]  # noqa: E731
        wide = self._blur(glow, 1.7)
        return up(wide), up(self._blur(tau, 1.1)), up(self._blur(wide, 3.0).max(axis=-1, keepdims=True))

    def crowd(self, cam, t: float):
        """The other galaxies, with more dots the larger they look."""
        m, p = self.m, self.now["crowd"]
        x, y, z = self.project(cam, p)
        r = self.radius * self.now["size"]
        near = np.maximum(z, 1.0)
        r_px = np.where(z > 4.0, cam["f"] * r / near, 0.0)
        # A galaxy brushing past the lens fades instead of filling the picture.
        clear = nm._s((z / max(cam["dist"], 60.0) - 0.45) / 0.6)
        ok = (r_px > 0) & (x > -1.6 * r_px) & (x < self.w + 1.6 * r_px) & (y > -1.6 * r_px) \
            & (y < self.h + 1.6 * r_px) & (clear > 0)
        pick = np.flatnonzero(ok)
        pick = pick[np.argsort(-r_px[pick])]
        # Close to our spiral the others stay in the background.
        self.hush = 0.42 + 0.58 * float(nm._s((cam["dist"] - 90.0) / 500.0))
        img, glow, used = m.zeros((self.h, self.w, 3)), 0.0, 0
        k = 4
        w, h = -(-self.w // k), -(-self.h // k)
        if ok[0]:                                       # the giant is always drawn smooth
            pick = pick[pick != 0]
            img = self._elliptical(cam, 0, x[0], y[0], z[0], r[0], float(clear[0]), img)
        # Golden galaxies turn from dots into smooth light as they grow, without a jump.
        smooth = np.where(self.kind < 2, nm._s((r_px / self.sc - 14.0) / 10.0), 0.0)
        for j in pick[smooth[pick] > 0.0]:
            img = self._elliptical(cam, j, x[j], y[j], z[j], r[j], float(clear[j] * smooth[j]), img)
        pick = pick[smooth[pick] < 1.0]
        for most, grains, least in CLOSE:
            here = pick[used:][: most]
            here = here[r_px[here] / self.sc > least]
            used += len(here)
            for kind in range(3):
                i = here[self.kind[here] == kind]
                if not i.size:
                    continue
                g = m.array(self.shape[kind][:grains].astype(np.float32))
                tone = m.array(self.tone[kind][:grains].astype(np.float32))
                turn = m.array((self.turned[i] * r[i, None, None]).astype(np.float32))
                q = m.einsum("gk,nkj->ngj", g, turn) + m.array(p[i].astype(np.float32))[:, None]
                u, v, _z = self.project_gpu(cam, q.reshape(-1, 3))
                e = (np.maximum(r_px[i] / self.sc, 1.5) ** 2 * self.sc ** 2 * self.gain[i] * clear[i] * (1.0 - smooth[i])
                     * (0.40 if kind < 2 else 0.40) * self.hush / grains)
                # The very bright middles are held back so they keep their colour.
                rgb = (m.array((e[:, None, None] * self.hue[i, None]).astype(np.float32)) * tone[None]).reshape(-1, 3)
                img = img + self.splat(u, v, rgb, max((1.1 if grains == GRAINS else 0.85) * self.sc, 0.55), reach=2)
                glow = glow + self.splat(u / k, v / k, rgb * (0.16 / k ** 2), 1.3, w, h)
        if not isinstance(glow, float):
            img = img + _resize_linear(self._blur(glow, 1.5), h * k, w * k)[: self.h, : self.w]
        return img

    def _elliptical(self, cam, j: int, x: float, y: float, z: float, r: float, clear: float, img):
        """A golden galaxy seen large: smooth starlight, bright in the middle, fading for ever."""
        m, disc = self.m, self.kind[j] == 1
        thick = np.array([1.0, 1.0, 0.16]) if disc else np.array([1.0, 0.86, 0.72])
        b = (thick[:, None] * self.turned[j]) @ cam["axes"][:2].T * (cam["f"] * r / z)
        q = np.linalg.inv(b.T @ b)
        # Only the patch it covers is worked out.
        far = 2.0 * cam["f"] * r / z + 4.0
        x0, x1 = max(int(x - far), 0), min(int(x + far), self.w)
        y0, y1 = max(int(y - far), 0), min(int(y + far), self.h)
        if x0 >= x1 or y0 >= y1:
            return img
        dx, dy = self.px[:, x0:x1] - x, y - self.py[y0:y1]
        d2 = float(q[0, 0]) * dx * dx + 2 * float(q[0, 1]) * dx * dy + float(q[1, 1]) * dy * dy
        d = m.sqrt(d2 + 1e-5)
        edge = m.exp(-m.maximum(d - 0.7, 0.0) ** 2 / 0.18)
        if disc:
            b2 = m.sqrt((dx * dx + dy * dy) / (0.30 * cam["f"] * r / z) ** 2 + 1e-5)
            body = 0.55 * m.exp(-d / 0.30) + 0.9 * (1.0 + (b2 / 0.16) ** 2) ** -1.3
        else:
            body = 1.5 * (1.0 + (d / 0.055) ** 2) ** -0.92
        warm = m.exp(-d / 0.35)[..., None]                 # redder towards the outside
        rgb = m.array([1.0, 0.68, 0.36]) * warm + m.array([1.0, 0.54, 0.24]) * (1.0 - warm)
        rgb = (body * edge)[..., None] * rgb * float(self.gain[j] * clear * self.hush * 1.7)
        return img.at[y0:y1, x0:x1].add(rgb)

    def light(self, t: float, mid: float, jitter, soft):
        m, now = self.m, self.now
        cam = self.camera(t, jitter)
        when = float(nm.clock(t))
        dt = when - now["when"]
        home, size = nm.spiral(when), now["size"]
        near = max(0.95 * self.sc, 0.55)
        q = self.far @ cam["axes"].T
        fz = np.maximum(-q[:, 2], 1e-3)
        back = self._dots(np.where(-q[:, 2] > 0.05, cam["cx"] + cam["f"] * q[:, 0] / fz, -1e3),
                          cam["cy"] - cam["f"] * q[:, 1] / fz, self.far_rgb, 0.8 * self.sc)
        glow, tau, _veil = soft
        x, rgb, unit = now["stars"]
        u, v, z = self._cast(cam, x, home, size)
        img = self.splat(u, v, rgb * self._flux(cam, z, 9.0e-5 * unit, size)[:, None], near, reach=2)
        gx, gv, g_rgb, _dust, skip = now["gas"]
        u, v, z = self._cast(cam, gx + gv * dt, home, size)
        img = img + self.splat(u, v, g_rgb * self._flux(cam, z, 4.6e-5 * skip, size)[:, None], near, reach=2)
        dim = m.exp(-tau * m.array([0.75, 1.05, 1.40]))
        img = (img + glow) * dim
        sx, sv, rgb = now["sparks"]
        u, v, z = self._cast(cam, sx + sv * dt, home, size)
        img = img + self.splat(u, v, rgb * self._flux(cam, z, 1.15e-3, size)[:, None], 1.15 * max(self.sc, 0.6))
        for at, gx, rgb in now["divers"]:
            u, v, z = self._cast(cam, gx, at, 1.25 * size)
            img = img + self.splat(u, v, rgb * self._flux(cam, z, 1.7e-3, size)[:, None], near, reach=2)
        # The cluster's own hot gas, a faint violet glow around the giant.
        if now["size"] > 1.0:
            hx, hy, hz = (float(a) for a in self.project(cam, np.zeros(3)))
            rr = m.sqrt((self.px - hx) ** 2 + (self.py - hy) ** 2) / (cam["f"] * 260.0 / max(hz, 1.0))
            img = img + (0.030 * (now["size"] - 1.0) * (1.0 + rr * rr) ** -1.5)[..., None] * m.array([0.62, 0.24, 1.0])
        img = img + self.wind(cam, t, when, home) + self.trail(cam, t, when)
        return img, back

    def wind(self, cam, t: float, when: float, home: np.ndarray):
        """Specks that ride with the hot gas, so its rush past the spiral can be seen."""
        on = float(nm._s((t - 10.6) / 1.8) * (1.0 - nm._s((t - 22.0) / 3.0)))
        if on <= 0.0:
            return 0.0
        box = 150.0
        rel = (self.specks * box - home) % box - 0.5 * box
        x, y, z = self.project(cam, rel + home)
        edge = np.prod(nm._s((0.5 * box - np.abs(rel)) / 18.0), axis=1)
        lv = on * edge * nm._s((z - 25.0) / 25.0) * 0.20 * np.minimum((80.0 / np.maximum(z, 20.0)) ** 1.5, 2.0)
        return self._dots(np.where(z > 5.0, x, -1e3), y, np.where(z > 5.0, lv, 0.0)[:, None]
                          * np.array([1.0, 0.50, 0.72]), max(0.9 * self.sc, 0.55))

    def trail(self, cam, t: float, when: float):
        """Our spiral's own path through the crowd, in the last shot."""
        on = float(nm._s((t - 27.6) / 2.0))
        if on <= 0.0:
            return 0.0
        k = np.linspace(1.0, 0.0, 2600)
        p = nm.spiral(when - k * min(760.0, when + 130.0))
        return self.line(cam, p, np.array([1.0, 0.86, 0.60]), 0.40 * on * (1.0 - k) ** 1.6, 1.1) \
            + self.line(cam, p[-900:], np.array([1.0, 0.80, 0.50]), 0.02 * on * (1.0 - k[-900:]) ** 2, 4.0)

    def quiet(self, t: float):
        """Dim what lies behind the words, softly."""
        m, k = self.m, self.sc

        def box(x1, y0, y1, soft):
            over = m.maximum(self.px / k - x1, 0.0) ** 2 + m.maximum(
                m.maximum(y0 - self.py / k, self.py / k - y1), 0.0) ** 2
            return m.exp(-0.5 * over / soft ** 2)

        return 1.0 - 0.66 * box(800.0, 200.0, 310.0, 80.0) - 0.60 * box(430.0, 1375.0, 1470.0, 60.0)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.actor.samples)
        self.prepare(t)
        base = self.camera(t)
        soft = self.smooth(base)
        others = self.crowd(base, t)
        m.eval(*soft, others)
        hush = self.quiet(t)[..., None]
        total = m.zeros((self.h, self.w, 3))
        turns = max(1, count // 2)                      # the crowd moves little: fewer looks at it
        for i in range(count):
            at = min(max(t + ((i + 0.5) / count - 0.5) * shutter_sec, 0.0), self.duration)
            jit = (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)
            if i % 2 == 0 and turns > 1:
                self.now["crowd"] = self._crowd_now(at)
                others = self.crowd(self.camera(at, jit), at)
            img, back = self.light(at, t, jit, soft)
            # What lies behind the spiral and its tail is hidden by their light.
            veil = m.clip(soft[2] * 3.2, 0.0, 0.88)
            img = img + others * (1.0 - veil)
            img = img / (1.0 + img.max(axis=-1, keepdims=True) / 1.6)
            total = total + (img + back) * hush
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        out = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(out)
        return np.array(out, copy=False)

    def _crowd_now(self, t: float) -> np.ndarray:
        when = float(nm.clock(t))
        return np.concatenate([np.zeros((1, 3)), nm.crowd_at(when), nm._at(nm.divers()["p"], when)[0]])

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}
        when = float(nm.clock(t))
        for name, p, r in (("Spiral", nm.spiral(when), nm.EDGE * self.bigger(t)),
                           ("Giant galaxy", np.zeros(3), 0.4 * GIANT_R)):
            x, y, z = (float(v) for v in self.project(cam, p))
            if z > 4.0:
                out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                             "r_px": round(cam["f"] * r / z, 4), "label_alpha": 0.0,
                             "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h)}
        return out


def _face(a: np.ndarray, b: np.ndarray, spin: float) -> np.ndarray:
    """A turn that takes direction a to direction b, then spins about b."""
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    first = np.eye(3) + k + k @ k / max(1.0 + c, 1e-6)
    q = np.array([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    return (np.eye(3) + math.sin(spin) * q + (1 - math.cos(spin)) * q @ q) @ first


def render_norma_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                      width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = NormaRenderer(spec, actor, width, height)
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
    return {"renderer": "gas_stripping", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
