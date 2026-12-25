"""Draws an earth_laps film: city lights, sunrise over the edge, and a day of gold laps.

One GPU pass per picture draws the ground (real night and day maps), the thin air
at the edge and the Sun. The laps and the station are points drawn on top.
"""
from __future__ import annotations

import json
import math
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from sim_core import earth_laps as el
from sim_core.kerr_raytracer_mlx import (
    _METAL_HEADER,
    KerrRaytracerMLX,
    _aces_filmic_srgb_mlx,
    _bloom_mlx,
    _halton,
    require_mlx,
)
from sim_core.well_grid_render import WellGridRenderer

TEXTURES = Path(__file__).resolve().parent.parent / "data" / "textures"
NIGHT, DAY = "nasa_black_marble_2016_3km.jpg", "nasa_blue_marble_2004_08_21600.jpg"
NEED = "download it as described in data/SOURCES.md (Earth at night)"

_HEAD = _METAL_HEADER + r"""
static inline float el_hash(float2 p) {
    p = fract(p * float2(0.1031f, 0.1030f)); p += dot(p, p.yx + 33.33f);
    return fract((p.x + p.y) * p.x * 97.31f);
}
static inline float el_noise(float3 p) {
    float3 i = floor(p), f = p - i;
    f = f * f * (3.0f - 2.0f * f);
    float v[2];
    for (int k = 0; k < 2; k++) {
        float2 q = i.xy + float(int(i.z) + k) * float2(37.0f, 17.0f);
        v[k] = mix(mix(el_hash(q), el_hash(q + float2(1, 0)), f.x),
                   mix(el_hash(q + float2(0, 1)), el_hash(q + float2(1, 1)), f.x), f.y);
    }
    return mix(v[0], v[1], f.z);
}
// One level of a map stored as square roots of light, n numbers a dot.
static inline float3 el_one(const device uint8_t* tex, const device int* lv, int l, int n, float2 uv) {
    int off = lv[3*l], w = lv[3*l+1], h = lv[3*l+2];
    float x = uv.x * float(w) - 0.5f, y = clamp(uv.y * float(h) - 0.5f, 0.0f, float(h) - 1.001f);
    int x0 = int(floor(x)), y0 = int(y);
    float2 k = float2(x - float(x0), y - float(y0));
    k = k * k * (3.0f - 2.0f * k);
    int xa = (x0 + w) % w, xb = (x0 + 1 + w) % w;
    float3 c = float3(0.0f);
    for (int j = 0; j < n; ++j) {
        float a = float(tex[off + n*(y0*w+xa) + j]), b = float(tex[off + n*(y0*w+xb) + j]);
        float d = float(tex[off + n*((y0+1)*w+xa) + j]), e = float(tex[off + n*((y0+1)*w+xb) + j]);
        c[j] = mix(mix(a*a, b*b, k.x), mix(d*d, e*e, k.x), k.y) / 65025.0f;
    }
    return c;
}
static inline float3 el_map(const device uint8_t* tex, const device int* lv, int levels, int n,
                            float2 uv, float lod) {
    lod = clamp(lod, 0.0f, float(levels) - 1.001f);
    int l = int(lod);
    return mix(el_one(tex, lv, l, n, uv), el_one(tex, lv, l + 1, n, uv), lod - float(l));
}
"""

_BODY = r"""
// p: W,H,cx,cy,f, pos3, right3, up3, back3, sun3, ground9, sun_seen, sun_low, night_gain
uint i = thread_position_in_grid.x;
int W = int(p[0]);
float2 px = float2(float(int(i) % W) + 0.5f, float(int(i) / W) + 0.5f);
float f = p[4];
float3 O = float3(p[5], p[6], p[7]), X = float3(p[8], p[9], p[10]);
float3 Y = float3(p[11], p[12], p[13]), Z = float3(p[14], p[15], p[16]);
float3 S = float3(p[17], p[18], p[19]);
float3 raw = ((px.x - p[2]) / f) * X + ((p[3] - px.y) / f) * Y - Z;
float len = length(raw);
float3 D = raw / len;
float b = dot(O, D), c = dot(O, O) - 1.0f;
float h = b * b - c;
float foot = 1.0f / (f * len);
float3 col = float3(0.0f);
float through = 1.0f;
if (h > 0.0f && -b - sqrt(h) > 0.0f) {
    through = 0.0f;
    float t = -b - sqrt(h);
    float3 N = normalize(O + t * D);
    float mu = dot(N, S), mv = clamp(-dot(N, D), 0.001f, 1.0f);
    float3 G = float3(dot(float3(p[20], p[21], p[22]), N), dot(float3(p[23], p[24], p[25]), N),
                      dot(float3(p[26], p[27], p[28]), N));
    float lat = asin(clamp(G.z, -1.0f, 1.0f)), lon = atan2(G.y, G.x);
    float2 uv = float2(fract(lon / 6.2831853f + 0.5f), 0.5f - lat / 3.14159265f);
    float spot = t * foot / pow(max(mv, 0.04f), 0.5f);
    float ln = log2(max(spot * float(nlv[1]) / 6.2831853f, 1e-4f));
    float ld = log2(max(spot * float(dlv[1]) / 6.2831853f, 1e-4f));
    float lamp = el_map(night, nlv, NL, 1, uv, ln).x;
    float3 land = el_map(day, dlv, DL, 3, uv, ld);
    float cloud = el_map(sky, clv, 2, 1, uv, 0.0f).x;
    float close = clamp(-ln / 2.0f, 0.0f, 1.0f);
    // Closer than the maps can show: break lamps and cloud into finer grain, in 3D so
    // it has no stretching away from the equator.
    if (close > 0.0f) {
        // Grain finer than about two pixels fades to its mean, or motion turns it to stripes.
        float a = mix(0.5f, el_noise(G * 4000.0f), clamp(2.5e-4f / (1.5f * spot) - 0.5f, 0.0f, 1.0f));
        float e = mix(0.5f, el_noise(G * 9000.0f + 7.0f), clamp(1.1e-4f / (1.5f * spot) - 0.5f, 0.0f, 1.0f));
        lamp *= mix(1.0f, 0.25f + 3.6f * a * a * (0.3f + 1.4f * e * e), close);
    }
    float puff = el_noise(G * 290.0f) * 0.55f + el_noise(G * 830.0f) * 0.30f + el_noise(G * 2230.0f) * 0.15f;
    cloud = clamp(cloud * mix(1.0f, 0.45f + 1.1f * puff, clamp(1.0f - 0.35f * ld, 0.0f, 1.0f)), 0.0f, 1.0f);
    float dark = 1.0f - smoothstep(-0.13f, 0.0f, mu);
    float3 glow = mix(float3(1.0f, 0.50f, 0.17f), float3(1.0f, 0.80f, 0.52f), clamp(lamp * 1.4f, 0.0f, 1.0f));
    col += glow * lamp * p[31] * dark * (1.0f - 0.55f * cloud) * exp(-0.05f / mv);
    // Moonlight, very faint, so the land is not a hole.
    col += (land * float3(0.5f, 0.75f, 1.3f) + 0.10f * cloud) * 0.034f * dark;
    float up = smoothstep(-0.06f, 0.22f, mu) * max(mu + 0.04f, 0.0f);
    float3 sunlight = mix(float3(1.0f, 0.42f, 0.16f), float3(1.0f, 0.97f, 0.92f), smoothstep(-0.02f, 0.30f, mu));
    float3 skin = mix(land * float3(1.0f, 1.0f, 1.05f), float3(0.80f), clamp(cloud * 1.1f, 0.0f, 0.95f));
    col += skin * sunlight * 1.9f * up;
    float3 H = normalize(S - D);
    float sea = smoothstep(0.02f, 0.0f, land.x - 0.45f * land.z) * (1.0f - cloud);
    col += sunlight * sea * 0.5f * pow(max(dot(N, H), 0.0f), 90.0f) * smoothstep(0.0f, 0.1f, mu);
    // Air in front of the ground, thicker towards the edge.
    float air = pow(1.0f - mv, 4.0f);
    col += float3(0.16f, 0.42f, 1.0f) * 0.75f * air * smoothstep(-0.10f, 0.25f, mu);
    col += float3(1.0f, 0.36f, 0.10f) * 0.24f * air * smoothstep(-0.16f, -0.02f, mu) * (1.0f - smoothstep(-0.02f, 0.14f, mu));
} else if (b < 0.0f) {
    // The thin edge of air, seen side on.
    float miss = (sqrt(max(dot(O, O) - b * b, 0.0f)) - 1.0f) * 6371.0f;
    float one = foot * (-b) * 6371.0f;
    float3 N = normalize(O - b * D);
    float mu = dot(N, S), ahead = clamp(dot(D, S), 0.0f, 1.0f);
    float near = pow(ahead, 24.0f);
    float hb = max(17.0f, 1.3f * one), ho = max(6.0f, 0.8f * one);
    float thin = sqrt(17.0f / hb);
    float lit = smoothstep(-0.20f, 0.12f, mu);
    float dusk = smoothstep(-0.17f, -0.03f, mu) * (1.0f - 0.8f * smoothstep(0.05f, 0.30f, mu));
    col += float3(0.10f, 0.36f, 1.0f) * thin * lit * exp(-miss / hb) * (0.9f + 2.2f * near);
    col += float3(0.45f, 0.75f, 1.0f) * thin * lit * exp(-miss / (0.45f * hb)) * (0.35f + 1.2f * near);
    col += float3(1.0f, 0.34f, 0.07f) * thin * dusk * exp(-miss / ho) * (0.5f + 3.0f * near);
    // Airglow: a real, faint green line about 90 km up on the night side.
    float line = (miss - 92.0f) / max(9.0f, one);
    col += float3(0.30f, 0.75f, 0.32f) * 0.030f * thin * exp(-line * line) * (1.0f - lit);
    col += float3(0.25f, 0.55f, 0.40f) * 0.008f * thin * step(miss, 92.0f) * (1.0f - lit);
    through = 1.0f - 0.9f * exp(-miss / 12.0f);
}
if (p[29] > 0.001f) {
    float ang = acos(clamp(dot(D, S), -1.0f, 1.0f));
    float2 q = float2(dot(S, X), dot(S, Y)) / max(-dot(S, Z), 1e-3f) * f;
    float2 v = float2(px.x - p[2], p[3] - px.y) - q;
    float way = atan2(v.y, v.x);
    float ray = pow(abs(cos(3.0f * way + 0.35f)), 260.0f) + 0.4f * pow(abs(cos(4.0f * way + 1.1f)), 500.0f);
    float3 tint = mix(float3(1.0f, 0.46f, 0.15f), float3(1.0f, 0.72f, 0.42f), p[30]);
    float disc = 1.0f - smoothstep(0.0055f, 0.0075f, ang);
    float shine = 2.2f * exp(-ang / 0.011f) + 0.26f * exp(-ang / 0.035f) + 0.016f * exp(-ang / 0.12f)
                + 0.30f * ray * exp(-ang / 0.030f);
    col += tint * p[29] * (30.0f * disc * through + shine);
}
out[i*4u] = col.x; out[i*4u+1u] = col.y; out[i*4u+2u] = col.z; out[i*4u+3u] = through;
"""


def _levels(img: np.ndarray, count: int) -> tuple[np.ndarray, np.ndarray]:
    """The map and ever smaller averages of it, as square roots of light."""
    import cv2

    parts, table, at = [], [], 0
    for _ in range(count):
        h, w = img.shape[:2]
        flat = (np.sqrt(np.clip(img, 0.0, 1.0)) * 255.0 + 0.5).astype(np.uint8).reshape(-1)
        parts.append(flat)
        table += [at, w, h]
        at += flat.size
        img = cv2.resize(img, (max(w // 2, 2), max(h // 2, 2)), interpolation=cv2.INTER_AREA)
    table += [0] * (24 - len(table))                      # short tables land in another memory type
    return np.concatenate(parts), np.array(table, np.int32)


def _open(name: str) -> Image.Image:
    if not (TEXTURES / name).is_file():
        raise FileNotFoundError(f"missing data/textures/{name}: {NEED}")
    limit, Image.MAX_IMAGE_PIXELS = Image.MAX_IMAGE_PIXELS, None
    try:
        im = Image.open(TEXTURES / name)
        im.load()
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    return im


@lru_cache(maxsize=1)
def earth_maps():
    m = require_mlx()
    n = np.asarray(_open(NIGHT).convert("RGB"))
    # Lamps are warm; the faint blue land painted into the map is taken out.
    lamp = np.clip((n[..., 0].astype(np.float32) - 0.45 * n[..., 2] - 6.0) / 150.0, 0.0, 1.0) ** 2.0
    del n
    night = _levels(lamp, 7)
    d = np.asarray(_open(DAY).convert("RGB").reduce(2), np.float32) / 255.0
    day = _levels(d ** 2.2, 6)
    c = np.asarray(Image.open(TEXTURES / "2k_earth_clouds.jpg").convert("L"), np.float32) / 255.0
    sky = _levels(np.clip((c - 0.10) / 0.80, 0.0, 1.0) ** 1.3, 2)
    return [m.array(a) for pair in (night, day, sky) for a in pair]

PARIS = (48.86, 2.35)


class EarthLapsRenderer(WellGridRenderer):
    def __init__(self, spec: Any, actor: Any, width: int, height: int,
                 rt: KerrRaytracerMLX | None = None) -> None:
        from blender_kit.camera_rigs import ContinuousOrbitRig

        m = self.m = require_mlx()
        self.actor, self.w, self.h = actor, width, height
        self.sc = width / 1080.0
        self.duration = float(spec.duration_sec)
        self.rig = ContinuousOrbitRig.from_spec_camera(spec.camera, width=width, height=height)
        self.maps = earth_maps()
        self.kernel = m.fast.metal_kernel(
            name="earth_laps", input_names=["p", "night", "nlv", "day", "dlv", "sky", "clv"],
            output_names=["out"], header=_HEAD,
            source="const int NL = 7, DL = 6;\n" + _BODY)
        rng = np.random.default_rng(11)
        d = rng.normal(size=(22000, 3))
        self.stars = d / np.linalg.norm(d, axis=1, keepdims=True)
        self.far_level = 0.008 + 0.55 * rng.random(22000) ** 16
        self.far_rgb = np.array([0.8, 0.88, 1.0]) + rng.random((22000, 1)) * [0.2, 0.0, -0.3]
        # The day's path, fixed to the ground it passed over.
        end = float(el.minutes(self.duration))
        self.p_min = np.linspace(0.0, end, int(3000 * end / el.LAP_MIN))
        self.path = el.STATION_R * el.ground(el.on_orbit(el.phase(self.p_min)), self.p_min)
        self.step = 2.0 * math.pi * el.STATION_R / 3000.0

    def camera(self, t: float, jitter=(0.0, 0.0)) -> dict[str, Any]:
        pos, _aim, right, up, back = self.rig.evaluate_full(t, el.camera_lookup)
        f = 0.5 * self.w / math.tan(math.radians(self.rig.evaluate_fov_x_deg(t)) * 0.5)
        return {"pos": np.asarray(pos), "axes": np.stack([right, up, back]), "f": f,
                "cx": 0.5 * self.w + jitter[0], "cy": 0.5 * self.h + jitter[1]}

    @staticmethod
    def hidden(cam, p: np.ndarray) -> np.ndarray:
        """True for points behind the Earth."""
        o, d = cam["pos"], p - cam["pos"]
        a, b = (d * d).sum(1), d @ o
        h = b * b - a * (float(o @ o) - 1.0)
        s = (-b - np.sqrt(np.maximum(h, 0.0))) / a
        return (h > 0.0) & (s > 0.0) & (s < 0.999)

    def dots(self, cam, p, rgb, sigma: float):
        m = self.m
        x, y, z = self.project(cam, p)
        edge = 4.0 * sigma
        ok = (z > 0.02) & (x > -edge) & (x < self.w + edge) & (y > -edge) & (y < self.h + edge)
        ok &= ~self.hidden(cam, p)
        if not ok.any():
            return 0.0
        return self.splat(m.array(x[ok].astype(np.float32)), m.array(y[ok].astype(np.float32)),
                          m.array(rgb[ok].astype(np.float32)), sigma)

    def laps(self, cam, t: float, turn: np.ndarray):
        """The gold path so far, and the station at its head."""
        now = float(el.minutes(t))
        n = int(np.searchsorted(self.p_min, now))
        if n < 2:
            return 0.0
        p = self.path[:n] @ turn
        z = np.linalg.norm(p - cam["pos"], axis=1)
        gap = cam["f"] * self.step / z                    # pixels between neighbours
        level = gap * el._s((z - 0.35) / 0.5) * float(self.actor.path_gain)
        age = (now - self.p_min[:n]) / el.LAP_MIN
        level *= 0.42 + 0.9 * np.exp(-age / 0.35)
        level *= el._s((self.p_min[:n] + 0.01) / 2.0)
        # Up close the dots would show as beads, so fill in between them there.
        near = np.flatnonzero((gap[:-1] > 1.0) & (level[:-1] > 0.0))
        if near.size:
            k = np.arange(8) / 8.0
            fill = (p[near, None] + k[None, :, None] * (p[near + 1] - p[near])[:, None]).reshape(-1, 3)
            keep = np.ones(n, dtype=bool)
            keep[near] = False
            p = np.concatenate([p[keep], fill])
            level = np.concatenate([level[keep], np.repeat(level[near] / 8.0, 8)])
        img = self.dots(cam, p, level[:, None] * np.array([1.0, 0.68, 0.28]),
                        max(0.95 * self.sc, 0.6))
        head = el.STATION_R * el.ground(el.on_orbit(el.phase(np.array([now]))), now) @ turn
        far = float(el._s((np.linalg.norm(head - cam["pos"]) - 0.35) / 0.5))
        white = np.array([[1.0, 0.93, 0.80]]) * far
        return img + self.dots(cam, head, 7.0 * white, 1.9 * self.sc) \
            + self.dots(cam, head, 0.35 * white, 8.0 * self.sc)

    def light(self, t: float, jitter=(0.0, 0.0)):
        m = self.m
        cam, axes = self.camera(t, jitter), el.frame_axes(t)
        a = float(el.turned(el.minutes(t)))
        spin = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0],
                         [0.0, 0.0, 1.0]])
        turn = spin @ axes.T                              # picture frame to turning Earth
        sun, o = axes @ el.SUN, cam["pos"]
        b = float(o @ sun)
        edge = (math.sqrt(max(float(o @ o) - b * b, 0.0)) - 1.0) * el.EARTH_KM if b < 0 else 999.0
        front = float(sun @ cam["axes"][2]) < -0.2
        seen = float(el._s((edge + 4.0) / 26.0)) if front else 0.0
        p = [self.w, self.h, cam["cx"], cam["cy"], cam["f"], *o, *cam["axes"].reshape(-1), *sun,
             *turn.reshape(-1), seen, float(el._s(edge / 90.0)), float(self.actor.light_gain)]
        out = self.kernel(inputs=[m.array(np.array(p, np.float32)), *self.maps],
                          grid=(self.w * self.h, 1, 1), threadgroup=(256, 1, 1),
                          output_shapes=[(self.w * self.h * 4,)], output_dtypes=[m.float32])[0]
        out = out.reshape(self.h, self.w, 4)
        self.far = self.stars @ axes.T
        return out[..., :3] + self.backdrop(cam) * out[..., 3:] + self.laps(cam, t, turn)

    def frame(self, t: float, shutter_sec: float, seed: int, dither: float) -> np.ndarray:
        m, count = self.m, int(self.actor.samples)
        t0, t1 = max(t - 0.5 * shutter_sec, 0.0), min(t + 0.5 * shutter_sec, self.duration)
        total = m.zeros((self.h, self.w, 3))
        for i in range(count):
            at = t0 + (i + 0.5) / count * (t1 - t0)
            total = total + m.minimum(self.light(
                at, (_halton(i + 1, 2) - 0.5, _halton(i + 1, 3) - 0.5)), 12.0)
            m.eval(total)
        hdr = total / float(count)
        hdr = hdr + _bloom_mlx(hdr, float(self.actor.bloom))
        rgb = _aces_filmic_srgb_mlx(hdr * float(self.actor.exposure), dither_lsb=dither,
                                    seed=seed, hue_keep=0.5)
        m.eval(rgb)
        return np.array(rgb, copy=False)

    def anchors(self, t: float) -> dict[str, Any]:
        cam, out = self.camera(t), {}

        def put(name: str, p, r: float) -> None:
            x, y, z = (float(v) for v in self.project(cam, np.asarray(p)))
            if z > 0.05:
                out[name] = {"u": round(x, 3), "v": round(y, 3), "z_cam": round(z, 4),
                             "r_px": round(r if r > 1.0 else cam["f"] * r / z, 4),
                             "in_frame": bool(0 <= x <= self.w and 0 <= y <= self.h),
                             "label_alpha": 0.0}

        d2 = float(cam["pos"] @ cam["pos"])
        if d2 < 4.0:                                      # low down, the horizon is the subject
            put("Horizon", el.camera_lookup("Ahead"), 0.02)
            # The horizon holds still while we fly at it, so a real city tells how
            # fast the ground goes by. Left out once it is behind us or over the edge.
            city = el.place(*PARIS, t)
            if float(city @ cam["pos"]) > 1.0:
                put("Paris", city, 0.004)
        put("Earth", np.zeros(3), cam["f"] / math.sqrt(max(d2 - 1.0, 0.01)))
        return out


def render_laps_film(spec: Any, actor: Any, frames: list[dict[str, Any]], out: Path, *,
                     width: int, height: int, fps: int, force: bool) -> dict[str, Any]:
    t0 = time.perf_counter()
    r = EarthLapsRenderer(spec, actor, width, height)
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
    return {"renderer": "earth_laps", "jobs": 1, "frames": len(frames),
            "wall_sec": round(wall, 4), "sec_per_frame": round(wall / max(1, len(frames)), 4)}
