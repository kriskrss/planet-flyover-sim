"""Draws a zoom_ladder film: solar system and black hole in one image.

Every layer is drawn in linear light at ``width_px / screen_width_km`` pixels
per kilometre, added together, then given one bloom and one tone map. The
black hole comes from the Kerr raytracer. While the screen is still inside
the shadow the raytracer itself returns black, so it needs no fade in.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core.kerr_raytracer_mlx import (
    KerrCameraConfig,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    iris_exposure,
    require_mlx,
)
from sim_core.zoom_ladder import (
    CAMERA_RG,
    EARTH_RADIUS_KM,
    PLANETS,
    SUN_RADIUS_KM,
    equatorial_to_ecliptic,
    recentre_weight,
    smoothstep,
    solar_system,
    sun_angle,
)

# Linear RGB. Orbits are tinted like the planet they belong to.
COLOURS = {
    "Sun": (1.0, 0.80, 0.50), "Mercury": (0.62, 0.55, 0.50),
    "Venus": (0.95, 0.72, 0.38), "Earth": (0.22, 0.52, 1.0),
    "Mars": (1.0, 0.34, 0.16), "Jupiter": (0.92, 0.62, 0.40),
    "Saturn": (0.95, 0.80, 0.50), "Uranus": (0.42, 0.85, 0.92),
    "Neptune": (0.25, 0.42, 1.0), "Moon": (0.75, 0.75, 0.78),
}
BACKDROP = (0.0012, 0.0017, 0.0030)
# Start tracing once the screen is half an r_g wide: all of it is shadow.
KERR_START_RG = 0.5
LABELLED = ("Venus", "Earth", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")


def camera_axes(elev_deg: float, azim_deg: float) -> np.ndarray:
    from blender_kit.camera_rigs import spherical_camera_basis

    return np.stack(spherical_camera_basis(elev_deg, azim_deg))


class LadderRenderer:
    def __init__(self, actor: Any, rg_km: float, width: int, height: int,
                 rt: KerrRaytracerMLX) -> None:
        self.m = require_mlx()
        self.actor, self.rg_km, self.rt = actor, rg_km, rt
        self.w, self.h = width, height
        self.scale = width / 1080.0
        self.bodies = solar_system(float(actor.epoch_jd))
        m = self.m
        self.px = m.arange(width, dtype=m.float32)[None, :] + 0.5
        self.py = m.arange(height, dtype=m.float32)[:, None] + 0.5
        data = Path(__file__).resolve().parent.parent / "data" / "textures"
        self.tex = {k: self._texture(data / f) for k, f in (
            ("day", "2k_earth_daymap.jpg"), ("night", "2k_earth_nightmap.jpg"),
            ("cloud", "2k_earth_clouds.jpg"))}
        self._make_stars()

    def _texture(self, path: Path) -> Any:
        img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
        return self.m.array(np.where(
            img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4))

    def _make_stars(self) -> None:
        # Decorative dust: fixed points spread evenly in log distance, so the
        # zoom always passes some. Seeded, never read as data.
        rng = np.random.default_rng(618)
        lo, hi = math.log(3.0e3), math.log(float(self.actor.stars_end_km))
        n = int(330 * (hi - lo))
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.dust = d * np.exp(rng.uniform(lo, hi, n))[:, None]
        self.dust_mag = 0.34 + 1.7 * rng.random(n) ** 4
        self.dust_rgb = np.array([0.72, 0.84, 1.0]) + rng.random((n, 1)) * np.array(
            [0.28, 0.08, -0.15])
        # Distant background: the same catalogue sky the raytracer bends.
        import csv
        import gzip

        path = Path(__file__).resolve().parent.parent / "data" / "hyg_v44.csv.gz"
        rows = []
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row["mag"] and float(row["mag"]) <= 7.5 and row["proper"] != "Sol":
                    rows.append((float(row["rarad"]), float(row["decrad"]),
                                 float(row["mag"])))
        ra, dec, mag = np.array(rows).T
        self.sky = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra),
                             np.sin(dec)], axis=1) @ equatorial_to_ecliptic().T
        self.sky_mag = np.clip(10 ** (-0.4 * (mag - 4.6)), 0.05, 2.5)

    # -- geometry ---------------------------------------------------------
    def view(self, s: dict[str, float]) -> dict[str, Any]:
        axes = camera_axes(s["elev_deg"], s["azim_deg"])
        k = self.w / s["screen_width_km"]
        focus = (1.0 - recentre_weight(s["screen_width_km"], self.actor.recentre_km)
                 ) * self.bodies["Earth"]["pos"]
        return {"axes": axes, "k": k, "focus": focus,
                "cx": s["uv_x"] * self.w, "cy": s["uv_y"] * self.h,
                "width_km": s["screen_width_km"]}

    def project(self, v: dict[str, Any], p: np.ndarray) -> tuple[Any, Any]:
        d = np.asarray(p) - v["focus"]
        return (v["cx"] + v["k"] * (d @ v["axes"][0]),
                v["cy"] - v["k"] * (d @ v["axes"][1]))

    def orbit_px(self, name: str, v: dict[str, Any]) -> float:
        return float(self.bodies[name]["orbit"]["a_km"]) * v["k"]

    def labels(self, v: dict[str, Any]) -> dict[str, float]:
        """Opacity of each object label at this zoom, 0 to 1."""
        out = {}
        for name in LABELLED:
            f = self.orbit_px(name, v) / self.w
            out[name] = float(smoothstep((f - 0.11) / 0.03)
                              * smoothstep((0.50 - f) / 0.06)
                              * smoothstep((v["width_km"] - 1.6e8) / 6.0e7))
        return out

    # -- layers -----------------------------------------------------------
    def splat(self, xs, ys, energy, rgb, sigma: float) -> np.ndarray:
        """Add soft round points to an image. Points off screen are dropped."""
        r = max(2, int(math.ceil(3.0 * sigma)))
        img = np.zeros((self.h * self.w, 3), dtype=np.float32)
        ok = (xs > -r) & (xs < self.w + r) & (ys > -r) & (ys < self.h + r)
        xs, ys, energy, rgb = xs[ok], ys[ok], energy[ok], rgb[ok]
        if not len(xs):
            return img.reshape(self.h, self.w, 3)
        ix, iy = np.floor(xs).astype(int), np.floor(ys).astype(int)
        off = np.arange(-r, r + 1)
        gx = np.exp(-0.5 * ((ix[:, None] + off + 0.5 - xs[:, None]) / sigma) ** 2)
        gy = np.exp(-0.5 * ((iy[:, None] + off + 0.5 - ys[:, None]) / sigma) ** 2)
        amp = energy[:, None, None] * gy[:, :, None] * gx[:, None, :]
        px = np.broadcast_to(ix[:, None, None] + off[None, None, :], amp.shape)
        py = np.broadcast_to(iy[:, None, None] + off[None, :, None], amp.shape)
        keep = (px >= 0) & (px < self.w) & (py >= 0) & (py < self.h)
        flat = (py * self.w + px)[keep]
        which = np.broadcast_to(np.arange(len(xs))[:, None, None], amp.shape)[keep]
        for c in range(3):
            img[:, c] = np.bincount(flat, amp[keep] * rgb[which, c],
                                    minlength=self.h * self.w)
        return img.reshape(self.h, self.w, 3)

    def stars(self, v0: dict[str, Any], v1: dict[str, Any]) -> np.ndarray:
        """Background stars, plus dust drawn as streaks across the shutter."""
        mid_w = math.sqrt(v0["width_km"] * v1["width_km"])
        end = float(self.actor.stars_end_km)
        fade = float(smoothstep(math.log(end / mid_w) / math.log(6.0)))
        img = np.zeros((self.h, self.w, 3), dtype=np.float32)
        if fade > 0.0:
            d = self.sky @ v0["axes"].T
            f = 0.5 * self.w / math.tan(math.radians(25.0))
            front = d[:, 2] < -0.2
            d = d[front]
            img += self.splat(
                v0["cx"] - f * d[:, 0] / d[:, 2], v0["cy"] + f * d[:, 1] / d[:, 2],
                0.55 * fade * self.sky_mag[front],
                np.ones((len(d), 3)) * np.array([0.85, 0.92, 1.0]),
                0.85 * self.scale)
        if not self.actor.star_streaks or fade <= 0.0:
            return img
        def at(v):
            q = self.dust @ v["axes"].T * v["k"]
            return v["cx"] + q[:, 0], v["cy"] - q[:, 1]
        (x0, y0), (x1, y1) = at(v0), at(v1)
        rho = np.hypot(x0 - v0["cx"], y0 - v0["cy"]) / self.w
        vis = smoothstep((rho - 0.05) / 0.30)
        ok = (vis > 0.01) & (rho < 1.3)
        x0, y0, x1, y1 = x0[ok], y0[ok], x1[ok], y1[ok]
        length = np.hypot(x1 - x0, y1 - y0)
        n = np.clip(np.ceil(length / (0.9 * self.scale)).astype(int), 1, 160)
        idx = np.repeat(np.arange(len(n)), n)
        frac = (np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[idx]
        # A streak spreads its light, softened so fast moments still read.
        energy = (float(smoothstep(fade * 2.0)) * self.dust_mag[ok] * vis[ok]
                  / n ** 0.55)[idx]
        return img + self.splat(
            x0[idx] + frac * (x1 - x0)[idx], y0[idx] + frac * (y1 - y0)[idx],
            energy, self.dust_rgb[ok][idx], 0.8 * self.scale)

    def orbits(self, v: dict[str, Any], smear: float = 0.0) -> Any:
        """Orbit lines. ``smear`` is the log zoom between shutter samples."""
        m = self.m
        # Widen each line to the gap between samples, so blur stays smooth.
        r2 = (self.px - v["cx"]) ** 2 + (self.py - v["cy"]) ** 2
        base = 0.95 * self.scale
        sigma = m.sqrt(base * base + (0.6 * smear) ** 2 * r2)
        out = m.zeros((self.h, self.w, 3))
        for name in (*PLANETS, "Moon"):
            b = self.bodies[name]
            size = self.orbit_px(name, v)
            f = size / self.w
            near = float(smoothstep(math.log(9.0 / f) / math.log(5.0))) if f < 9.0 else 0.0
            level = near * min(1.0, (size / (26.0 * self.scale)) ** 1.5)
            if level < 0.01:
                continue
            ax = v["axes"][:2] * np.array([[1.0], [-1.0]]) * v["k"]
            p, q = ax @ b["orbit"]["p"], ax @ b["orbit"]["q"]
            cx, cy = self.project(v, b["about"] + b["orbit"]["centre"])
            inv = np.linalg.inv(np.stack([p, q], axis=1))
            dx, dy = self.px - float(cx), self.py - float(cy)
            c = float(inv[0, 0]) * dx + float(inv[0, 1]) * dy
            s = float(inv[1, 0]) * dx + float(inv[1, 1]) * dy
            rho = m.sqrt(c * c + s * s) + 1e-9
            gx = (float(inv[0, 0]) * c + float(inv[1, 0]) * s) / rho
            gy = (float(inv[0, 1]) * c + float(inv[1, 1]) * s) / rho
            dist = (rho - 1.0) / m.sqrt(gx * gx + gy * gy + 1e-20)
            line = m.exp(-0.5 * (dist / sigma) ** 2) * base / sigma
            behind = (b["orbit"]["e_now"] - m.arctan2(s, c)) % (2.0 * math.pi)
            tail = 0.16 + 0.84 * m.exp(-behind / 1.5)
            out = out + (0.85 * level * line * tail)[..., None] * m.array(COLOURS[name])
        return out

    def glow(self, x: float, y: float, core: float, rgb, level: float,
             halo: float = 0.0) -> Any:
        m = self.m
        r2 = (self.px - float(x)) ** 2 + (self.py - float(y)) ** 2
        g = m.exp(-0.5 * r2 / (core * core))
        if halo > 0.0:
            g = g + halo / (1.0 + r2 / (6.0 * core * core)) ** 1.5
        return (level * g)[..., None] * m.array(rgb)

    def dots(self, v: dict[str, Any]) -> Any:
        m, sc = self.m, self.scale
        out = m.zeros((self.h, self.w, 3))
        neptune = self.orbit_px("Neptune", v)
        x, y = self.project(v, np.zeros(3))
        true_r = SUN_RADIUS_KM * v["k"]
        if -400 < x < self.w + 400 and -400 < y < self.h + 400:
            # Below a pixel the Sun is a fixed glow that shrinks with the
            # planets' orbits, so the last frames keep one clean point.
            size = float(np.clip(neptune / (420.0 * sc), 0.42, 1.0))
            core = max(true_r, 4.4 * sc * size)
            out = out + self.glow(x, y, core, COLOURS["Sun"], 2.6, 0.22 * size)
        for name in (*PLANETS, "Moon"):
            orbit = self.orbit_px(name, v)
            level = float(smoothstep((orbit / sc - 5.0) / 22.0))
            if name == "Earth":
                # The globe takes over once it is wider than the dot.
                level *= float(smoothstep((5.0 - EARTH_RADIUS_KM * v["k"] / sc) / 3.0))
            if name == "Moon":
                level = float(smoothstep((orbit / sc - 14.0) / 30.0))
            if level < 0.01:
                continue
            x, y = self.project(v, self.bodies[name]["pos"])
            if not (-60 < x < self.w + 60 and -60 < y < self.h + 60):
                continue
            big = 2.5 if name in ("Jupiter", "Saturn", "Earth") else 2.0
            out = out + self.glow(x, y, big * sc, COLOURS[name], 1.7 * level, 0.10)
        return out

    def _sample(self, tex: Any, lon: Any, lat: Any) -> Any:
        m = self.m
        h, w = int(tex.shape[0]), int(tex.shape[1])
        fx = (lon / (2.0 * math.pi) + 0.5) % 1.0 * w - 0.5
        fy = m.clip((0.5 - lat / math.pi) * h - 0.5, 0.0, h - 1.001)
        x0, y0 = m.floor(fx), m.floor(fy)
        tx, ty = (fx - x0)[..., None], (fy - y0)[..., None]
        xi, yi = x0.astype(m.int32), y0.astype(m.int32)
        flat = tex.reshape(-1, 3)
        def g(dx, dy):
            return m.take(flat, m.minimum(yi + dy, h - 1) * w + (xi + dx) % w, axis=0)
        return ((g(0, 0) * (1 - tx) + g(1, 0) * tx) * (1 - ty)
                + (g(0, 1) * (1 - tx) + g(1, 1) * tx) * ty)

    def earth(self, v: dict[str, Any]) -> tuple[Any, Any] | None:
        """(light, coverage) of the globe, lit from the real Sun direction."""
        m = self.m
        r = EARTH_RADIUS_KM * v["k"]
        if r < 0.6 * self.scale:
            return None
        cx, cy = self.project(v, self.bodies["Earth"]["pos"])
        x, y = (self.px - float(cx)) / r, (float(cy) - self.py) / r
        rr = m.sqrt(x * x + y * y)
        cover = m.clip((1.0 - rr) * r + 0.5, 0.0, 1.0)
        z = m.sqrt(m.maximum(1.0 - rr * rr, 0.0))
        # Outside the globe, reuse the nearest edge point (keeps values finite).
        out_r = m.maximum(rr, 1.0)
        x, y = x / out_r, y / out_r
        axes = v["axes"]
        n = [x * float(axes[0, i]) + y * float(axes[1, i]) + z * float(axes[2, i])
             for i in range(3)]
        sun = -self.bodies["Earth"]["pos"]
        sun = sun / np.linalg.norm(sun)
        lit = sum(n[i] * float(sun[i]) for i in range(3))
        eq = equatorial_to_ecliptic().T
        g = [sum(n[j] * float(eq[i, j]) for j in range(3)) for i in range(3)]
        lat = m.arcsin(m.clip(g[2], -1.0, 1.0))
        lon = m.arctan2(g[1], g[0]) - sun_angle(float(self.actor.epoch_jd))
        lon = (lon + math.pi) % (2.0 * math.pi) - math.pi
        cloud = self._sample(self.tex["cloud"], lon + 0.35, lat)[..., :1]
        day = self._sample(self.tex["day"], lon, lat)
        night = self._sample(self.tex["night"], lon, lat)
        dl = m.maximum(lit, 0.0)[..., None]
        edge = m.clip((lit + 0.10) / 0.22, 0.0, 1.0)[..., None]
        half = sun + axes[2]
        half = half / np.linalg.norm(half)
        spec = m.maximum(sum(n[i] * float(half[i]) for i in range(3)), 0.0) ** 60
        water = m.clip((day[..., 2:3] - day[..., :1]) * 14.0, 0.0, 1.0)
        ground = day * 1.15 * (1.0 - 0.9 * cloud) + 0.95 * cloud
        rim = (1.0 - z) ** 2.6
        light = (ground * dl * 1.55
                 + (spec[..., None] * water * (1.0 - cloud) * 0.55)
                 * m.array([1.0, 0.92, 0.78]) * edge
                 + night * night * 5.0 * (1.0 - edge) * m.array([1.0, 0.78, 0.48])
                 + (rim[..., None] * (0.06 + 1.3 * dl)) * m.array([0.20, 0.48, 1.0]))
        halo = m.exp(-m.maximum(rr - 1.0, 0.0) / 0.020) * (1.0 - cover)
        air = (halo * m.clip(lit + 0.25, 0.0, 1.0) * 0.75)[
            ..., None] * m.array([0.16, 0.42, 1.0])
        return light * cover[..., None] + air, cover[..., None]

    # -- frame ------------------------------------------------------------
    def kerr_config(self, s: dict[str, float], disc_m: float) -> KerrCameraConfig:
        a = self.actor
        w_rg = s["screen_width_km"] / self.rg_km
        return KerrCameraConfig(
            width=self.w, height=self.h, a_star=float(a.spin_a_star),
            r_obs_rg=CAMERA_RG, inclination_deg=90.0 - s["elev_deg"],
            azimuth_deg=s["azim_deg"],
            fov_x_deg=math.degrees(2.0 * math.atan(0.5 * w_rg / CAMERA_RG)),
            shift_px=((s["uv_x"] - 0.5) * self.w, (s["uv_y"] - 0.5) * self.h),
            sim_time=300.0 + disc_m, disk_style="plasma",
            disk_coherence_m=float(a.disk_coherence_m),
            r_disk_out_rg=float(a.disk_outer_rg),
            disk_exposure=float(a.disk_exposure),
            star_exposure=float(a.star_exposure), bg_rgb_linear=BACKDROP)

    def needs_kerr(self, s: dict[str, float]) -> bool:
        return s["screen_width_km"] >= KERR_START_RG * self.rg_km

    def solar_light(self, s: dict[str, float], smear: float = 0.0) -> Any:
        v = self.view(s)
        light = self.orbits(v, smear) + self.dots(v)
        globe = self.earth(v)
        if globe is not None:
            light = light * (1.0 - globe[1]) + globe[0]
        return light

    def frame(self, at, exposure: float, seed: int, dither: float) -> np.ndarray:
        """``at(f)`` gives (camera state, disc time) at shutter position f."""
        m, a = self.m, self.actor
        count = int(a.samples)
        total = m.zeros((self.h, self.w, 3))
        smear = abs(math.log(at(0.5)[0]["screen_width_km"]
                             / at(-0.5)[0]["screen_width_km"])) / count
        for i in range(count):
            s, disc_m = at((i + 0.5) / count - 0.5)
            jx, jy = _halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5
            moved = {**s, "uv_x": s["uv_x"] + jx / self.w,
                     "uv_y": s["uv_y"] + jy / self.h}
            light = self.solar_light(moved, smear)
            if self.needs_kerr(s):
                hdr, _ = self.rt.render_frame_raw(self.kerr_config(moved, disc_m))
                light = light + m.minimum(hdr * exposure, 16.0)
            total = total + light
            m.eval(total)
        v0, v1 = self.view(at(-0.5)[0]), self.view(at(0.5)[0])
        mid = at(0.0)[0]
        stars = m.array(self.stars(v0, v1))
        # The empty sky darkens with the stars, reaching black in the shadow.
        fade = float(smoothstep(math.log(
            float(a.stars_end_km) / mid["screen_width_km"]) / math.log(6.0)))
        stars = stars + fade * m.array(BACKDROP)
        globe = self.earth(self.view(mid))
        if globe is not None:
            stars = stars * (1.0 - globe[1])
        hdr = total / float(count) + stars
        if a.bloom > 0.0:
            hdr = hdr + _bloom_mlx(hdr, float(a.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr, dither_lsb=dither, seed=seed, hue_keep=0.55)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, s: dict[str, float]) -> dict[str, Any]:
        v = self.view(s)
        out: dict[str, Any] = {}

        def add(name: str, p: np.ndarray, r_km: float, alpha: float) -> None:
            x, y = (float(c) for c in self.project(v, p))
            out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": 1.0,
                         "r_px": round(max(r_km * v["k"], 0.0), 4),
                         "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                         "label_alpha": round(alpha, 4)}

        add("Earth", self.bodies["Earth"]["pos"], EARTH_RADIUS_KM, 0.0)
        for name, alpha in self.labels(v).items():
            if name == "Earth":
                out["Earth"]["label_alpha"] = round(alpha, 4)
            elif alpha > 0.004:
                add(name, self.bodies[name]["pos"], 0.0, alpha)
        w_rg = v["width_km"] / self.rg_km
        if w_rg > 9.0:
            add("Our solar system", np.zeros(3), 0.0,
                float(smoothstep((w_rg - 12.0) / 6.0)))
            # Left of the dot is black shadow; right of it is bright gas.
            out["Our solar system"]["label_side"] = "left"
        return out


def render_ladder_film(spec: Any, actor: Any, truth: Any, frames: list[dict[str, Any]],
                       out: Path, rt: KerrRaytracerMLX, *, width: int, height: int,
                       fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = len(frames)
    index = np.arange(n, dtype=np.float64)
    track = {k: np.asarray(truth[f"zoom_{k}"], dtype=np.float64) for k in (
        "screen_width_km", "elev_deg", "azim_deg", "uv_x", "uv_y")}
    log_w = np.log(track.pop("screen_width_km"))
    lr = LadderRenderer(actor, float(truth["zoom_rg_km"]), width, height, rt)

    def state(x: float) -> tuple[dict[str, float], float]:
        x = min(max(x, 0.0), n - 1.0)
        s = {k: float(np.interp(x, index, arr)) for k, arr in track.items()}
        s["screen_width_km"] = math.exp(float(np.interp(x, index, log_w)))
        return s, float(actor.disk_m_per_sec) * x / fps

    metered = np.array([
        rt.meter(lr.kerr_config(*state(i))) if lr.needs_kerr(state(i)[0]) else 0.0
        for i in range(n)])
    lit = metered > 0.05
    if lit.any():
        # Hold the first lit exposure through the dark, so it cannot flare.
        metered[: int(np.argmax(lit))] = metered[int(np.argmax(lit))]
    exposure = iris_exposure(metered, fps)
    frames_dir = out / "frames_3d"
    frames_dir.mkdir(parents=True, exist_ok=True)
    dither = min(float(spec.look.dither_amplitude_lsb), 1.5)
    anchors = []
    for i in range(n):
        path = frames_dir / f"frame_{i:04d}.png"
        if force or not path.exists():
            Image.fromarray(lr.frame(
                lambda f, i=i: state(i + f * float(actor.shutter)),
                float(exposure[i]), i + 1, dither)).save(path, compress_level=1)
        s = state(i)[0]
        anchors.append({
            "frame": i, "t_sec": float(frames[i].get("t_sec", i / fps)),
            "t_yr": float(frames[i].get("t_yr", 0.0)),
            "rate_label": str(frames[i].get("rate_label", "")),
            "screen_width_km": s["screen_width_km"], "anchors": lr.anchors(s)})
    (out / "screen_anchors.json").write_text(json.dumps({
        "width": width, "height": height, "fps": fps, "num_frames": n,
        "frames": anchors}, indent=2) + "\n", encoding="utf-8")
    (out / "kerr_exposure.json").write_text(json.dumps(
        {"exposure": [round(float(e), 5) for e in exposure]}) + "\n", encoding="utf-8")
    wall = time.perf_counter() - t0
    return {"renderer": "zoom_ladder", "jobs": 1, "frames": n,
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, n), 4)}
