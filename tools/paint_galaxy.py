"""Paint a richer Milky Way disk texture (2048x2048 RGBA).

Replaces the soft two-arm legacy galaxy_disk.png. Structure: warm
bulge with a bar, two bright major arms and two fainter arms on a
logarithmic spiral, blue-white star-forming knots along the arms,
dark dust lanes on the inner edge of the major arms, and a faint
blue exponential disk under everything. Run inside the sim repo env:
    uv run python tools/paint_galaxy.py
Writes data/textures/galaxy_disk.png (the old file is kept as
galaxy_disk_v1.png).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image

S = 2048
HALF = S / 2.0
rng = np.random.default_rng(710)

# Coordinate grids in units of the disk radius (1.0 = texture edge).
yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
x = (xx - HALF) / HALF
y = (yy - HALF) / HALF
rr = np.hypot(x, y)
theta = np.arctan2(y, x)

light = np.zeros((S, S, 3), dtype=np.float64)


def stamp(field: np.ndarray, cx: float, cy: float, sigma: float, amp: float) -> None:
    """Add a gaussian blob into a 2D field. cx, cy, sigma in pixels."""
    r = int(max(2, sigma * 3))
    x0, x1 = int(cx) - r, int(cx) + r + 1
    y0, y1 = int(cy) - r, int(cy) + r + 1
    if x1 <= 0 or y1 <= 0 or x0 >= S or y0 >= S:
        return
    gx0, gy0 = max(0, x0), max(0, y0)
    gx1, gy1 = min(S, x1), min(S, y1)
    xs = np.arange(gx0, gx1) - cx
    ys = np.arange(gy0, gy1) - cy
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
    field[gy0:gy1, gx0:gx1] += amp * g


def stamp_rgb(cx: float, cy: float, sigma: float, rgb: np.ndarray, amp: float) -> None:
    r = int(max(2, sigma * 3))
    x0, x1 = int(cx) - r, int(cx) + r + 1
    y0, y1 = int(cy) - r, int(cy) + r + 1
    if x1 <= 0 or y1 <= 0 or x0 >= S or y0 >= S:
        return
    gx0, gy0 = max(0, x0), max(0, y0)
    gx1, gy1 = min(S, x1), min(S, y1)
    xs = np.arange(gx0, gx1) - cx
    ys = np.arange(gy0, gy1) - cy
    g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2.0 * sigma * sigma))
    light[gy0:gy1, gx0:gx1] += amp * g[:, :, None] * rgb[None, None, :]


# 1. Faint blue exponential disk under everything.
disk = 0.20 * np.exp(-np.maximum(rr - 0.06, 0.0) / 0.46)
light += disk[:, :, None] * np.array([0.50, 0.62, 0.85])[None, None, :]

# 2. Warm bulge and bright core.
bulge = 1.05 * np.exp(-((rr / 0.15) ** 2))
light += bulge[:, :, None] * np.array([1.0, 0.80, 0.52])[None, None, :]
core = 0.95 * np.exp(-((rr / 0.05) ** 2))
light += core[:, :, None] * np.array([1.0, 0.93, 0.78])[None, None, :]

# 3. The bar: an elongated warm ridge through the centre.
bar_ang = math.radians(24.0)
xb = x * math.cos(bar_ang) + y * math.sin(bar_ang)
yb = -x * math.sin(bar_ang) + y * math.cos(bar_ang)
bar_r = np.sqrt((xb / 2.1) ** 2 + yb ** 2)
bar = 0.5 * np.exp(-((bar_r / 0.115) ** 2)) * np.exp(-((np.abs(xb) / 0.30) ** 2))
light += bar[:, :, None] * np.array([1.0, 0.79, 0.50])[None, None, :]

# 4. Arms. Logarithmic spirals starting near the bar ends. Two major
# arms (bright, full length) and two minor arms (dimmer, shorter).
pitch = 0.42  # open winding: about 0.8 of a turn centre to edge, reads as arms not rings
r0 = 0.16
dust = np.zeros((S, S), dtype=np.float64)

arm_specs = [
    # (phase, brightness, max_r, is_major)
    (bar_ang, 1.0, 1.00, True),
    (bar_ang + math.pi, 1.0, 1.00, True),
    (bar_ang + math.pi / 2.0, 0.42, 0.82, False),
    (bar_ang + 3.0 * math.pi / 2.0, 0.42, 0.82, False),
]

for phase, bright, r_max, major in arm_specs:
    n_samples = 2400 if major else 1300
    radii = np.sort(rng.uniform(r0, r_max * 0.92, size=n_samples))
    # Diffuse pass first: a broad faint band under the detailed spine,
    # so the arm reads as a band of stars, not a thread.
    for rad in radii[::3]:
        spine = phase + math.log(rad / r0) / pitch
        env = math.sin(math.pi * min(1.0, (rad - r0) / (r_max - r0)) ** 0.8) ** 0.7
        env = 0.25 + 0.75 * env
        width = (0.020 + 0.050 * rad) / max(rad, 0.05)
        th = spine + rng.normal(0.0, width * 0.9)
        t = min(1.0, rad / 0.85)
        rgb = np.array([1.0 - 0.30 * t, 0.88 - 0.08 * t, 0.68 + 0.30 * t])
        stamp_rgb(rad * math.cos(th) * HALF + HALF, rad * math.sin(th) * HALF + HALF,
                  (0.006 + 0.016 * rad) * HALF * 3.2, rgb,
                  bright * env * rng.uniform(0.010, 0.026))
    for rad in radii:
        spine = phase + math.log(rad / r0) / pitch
        # Brightness envelope: rises out of the bulge, peaks mid-arm.
        env = math.sin(math.pi * min(1.0, (rad - r0) / (r_max - r0)) ** 0.8) ** 0.7
        env = 0.25 + 0.75 * env
        width = (0.020 + 0.050 * rad) / max(rad, 0.05)  # angular sigma
        th = spine + rng.normal(0.0, width * 0.55)
        sigma_px = (0.006 + 0.016 * rad) * HALF * rng.uniform(0.7, 1.4)
        # Colour: warm near the centre, blue-white further out.
        t = min(1.0, rad / 0.85)
        rgb = np.array([
            1.0 - 0.34 * t,
            0.88 - 0.10 * t,
            0.66 + 0.34 * t,
        ])
        amp = bright * env * rng.uniform(0.015, 0.05)
        stamp_rgb(rad * math.cos(th) * HALF + HALF, rad * math.sin(th) * HALF + HALF,
                  sigma_px, rgb, amp)
        # Dust lane on the inner edge of major arms.
        if major and rng.random() < 0.8:
            th_d = spine - 0.10 - rng.normal(0.0, 0.02)
            stamp(dust, rad * math.cos(th_d) * HALF + HALF,
                  rad * math.sin(th_d) * HALF + HALF,
                  sigma_px * 0.8, rng.uniform(0.06, 0.18))
    # Star-forming knots: small, bright, blue-white, a few pink.
    n_knots = 300 if major else 120
    for _ in range(n_knots):
        rad = rng.uniform(r0 + 0.05, r_max * 0.90)
        spine = phase + math.log(rad / r0) / pitch
        width = (0.020 + 0.050 * rad) / max(rad, 0.05)
        th = spine + rng.normal(0.0, width * 0.8)
        sigma_px = rng.uniform(1.5, 5.0)
        if rng.random() < 0.06:
            rgb = np.array([1.0, 0.52, 0.62])  # HII pink
        else:
            rgb = np.array([0.78, 0.86, 1.0])
        stamp_rgb(rad * math.cos(th) * HALF + HALF, rad * math.sin(th) * HALF + HALF,
                  sigma_px, rgb, rng.uniform(0.15, 0.45))

# 5. Dust dims the disk and arms, less so the bulge.
dust_factor = np.clip(dust, 0.0, 1.0)
disk_zone = np.clip((rr - 0.10) / 0.25, 0.0, 1.0)
light *= (1.0 - 0.55 * dust_factor * disk_zone)[:, :, None]

# 6. Fine grain so the disk does not read as smooth plastic.
grain_small = rng.normal(0.0, 1.0, size=(256, 256))
grain_img = Image.fromarray(((grain_small - grain_small.min()) /
                             np.ptp(grain_small) * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)
grain = np.asarray(grain_img, dtype=np.float64) / 255.0
light *= (0.90 + 0.20 * grain)[:, :, None]

# 6b. Soft tonemap: colour survives in the bright arm cores.
light = light / (1.0 + 0.55 * light)

# 7. Alpha from luminance, soft outer falloff.
lum = light.mean(axis=2)
alpha = np.clip(lum * 1.35, 0.0, 1.0)
alpha *= np.clip((0.99 - rr) / 0.08, 0.0, 1.0)
alpha = np.maximum(alpha, disk * 0.9)

out = np.zeros((S, S, 4), dtype=np.uint8)
out[:, :, :3] = (np.clip(light, 0.0, 1.0) * 255).astype(np.uint8)
out[:, :, 3] = (np.clip(alpha, 0.0, 1.0) * 255).astype(np.uint8)

tex_dir = Path(__file__).resolve().parent.parent / "data" / "textures"
old = tex_dir / "galaxy_disk.png"
if old.exists() and not (tex_dir / "galaxy_disk_v1.png").exists():
    old.rename(tex_dir / "galaxy_disk_v1.png")
Image.fromarray(out, "RGBA").save(old)
print("wrote", old, old.stat().st_size, "bytes")
