"""Write a flight's camera into its film from a short list of points.

    .venv/bin/python -m tools.flight_path a-year-that-lasts-18-hours

Edit films/<slug>/path.yaml, run this, then run make preflight. It rewrites only `guide:` and the
camera `keyframes:` in spec.yaml. Never edit those two by hand.

path.yaml, kind `round` (a long way around a planet):
    each point: second, km north, km east, km above the ground, compass, pitch from the local level, width of view, bank
path.yaml, kind `flat` (near one place):
    each point: second, km east, km north, km up, compass, pitch, width of view, bank
Compass and angles are in degrees. Pitch below 0 looks down.
`reach` is how far ahead of the camera the unseen point it follows flies, as a share of the height
(round) or of the distance to `centre` (flat).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent


def spline(t: np.ndarray, v: np.ndarray):
    """A natural cubic spline: speed and turning never jump."""
    n, h = len(t), np.diff(t)
    a, b = np.eye(n), np.zeros_like(v)
    for i in range(1, n - 1):
        a[i, i - 1:i + 2] = h[i - 1], 2 * (h[i - 1] + h[i]), h[i]
        b[i] = 6 * ((v[i + 1] - v[i]) / h[i] - (v[i] - v[i - 1]) / h[i - 1])
    bend = np.linalg.solve(a, b)

    def at(x: float) -> np.ndarray:
        i = int(np.clip(np.searchsorted(t, x, "right") - 1, 0, n - 2))
        q = (x - t[i]) / h[i]
        p = 1 - q
        return p * v[i] + q * v[i + 1] + ((p ** 3 - p) * bend[i] + (q ** 3 - q) * bend[i + 1]) * h[i] ** 2 / 6
    return at


def round_points(keys: list[list[float]], radius: float, step: float = 0.8, near: tuple[float, float] = (30.0, 10.0)) -> list[list[float]]:
    """Points around a planet, as flat points seen from the landing place."""
    k = np.asarray(keys, float)
    if k.ndim != 2 or k.shape[1] != 8 or len(k) < 3 or (np.diff(k[:, 0]) <= 0).any() or (k[:, 3] <= 0).any():
        raise ValueError("a round path needs three or more points of 8 numbers, in order of time, all above the ground")
    v = k[:, 1:].copy()
    v[:, 0], v[:, 1], v[:, 2] = np.arcsinh(v[:, 0] / near[0]), np.arcsinh(v[:, 1] / near[1]), np.log(v[:, 2])
    at, out = spline(k[:, 0], v), []
    for t in np.linspace(k[0, 0], k[-1, 0], int(round((k[-1, 0] - k[0, 0]) / step)) + 1):
        n, e, h, compass, pitch, fov, bank = at(t)
        north_a, east_a, h = near[0] * math.sinh(n) / radius, near[1] * math.sinh(e) / radius, math.exp(h)
        up = np.array([math.sin(east_a), math.sin(north_a) * math.cos(east_a), math.cos(north_a) * math.cos(east_a)])
        north = np.array([0.0, math.cos(north_a), -math.sin(north_a)])
        a, b = math.radians(compass), math.radians(pitch)
        aim = math.cos(b) * (math.sin(a) * np.cross(north, up) + math.cos(a) * north) + math.sin(b) * up
        out.append([round(float(t), 3), *(up * (radius + h) - [0, 0, radius]), math.degrees(math.atan2(aim[0], aim[1])),
                    math.degrees(math.asin(np.clip(aim[2], -1, 1))), fov, bank])
    return out


def write(spec: str, points: list[list[float]], reach: float, least_km: float, radius: float = 0.0, centre=(0.0, 0.0, 0.0)) -> str:
    """The film's settings with a new camera."""
    guide, frames = [], []
    for t, x, y, z, compass, pitch, fov, bank in points:
        far = math.hypot(math.hypot(x - centre[0], y - centre[1]), z - centre[2] + radius) - radius
        d = max(least_km, round(reach * far, 3))
        a, e = math.radians(compass), math.radians(pitch)
        q = np.array([x, y, z]) + d * np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
        guide.append(f"  - [{t:g}, " + ", ".join(f"{c:.6f}" for c in q) + "]\n")
        frames.append(f"  - {{t_sec: {t:g}, target: Guide, dist: {d}, elev_deg: {-pitch:.4f}, azim_deg: {270 - compass:.4f}, fov_x_deg: {fov:.3f}, roll_deg: {bank:.3f}}}\n")
    for name, lines in (("guide", guide), ("keyframes", frames)):
        spec, n = re.subn(rf"(?m)^(  {name}:\n)(?:  - .*\n)+", lambda m, lines=lines: m[1] + "".join(lines), spec)
        if n != 1:
            raise ValueError(f"spec.yaml needs exactly one list called {name}")
    return spec


def main() -> int:
    if len(sys.argv) != 2 or sys.argv[1].startswith("-"):
        raise SystemExit(__doc__)
    film = ROOT / "films" / sys.argv[1]
    plan = yaml.safe_load((film / "path.yaml").read_text())
    radius = float(plan.get("radius_km", 0.0)) if plan["kind"] == "round" else 0.0
    points = round_points(plan["points"], radius, float(plan.get("step_sec", 0.8))) if plan["kind"] == "round" else plan["points"]
    file = film / "spec.yaml"
    new = write(file.read_text(), points, float(plan["reach"]), float(plan["least_km"]), radius, plan.get("centre", (0.0, 0.0, 0.0)))
    file.write_text(new)
    print(f"{file}: {len(points)} camera points written. Now run: make preflight SLUG={sys.argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
