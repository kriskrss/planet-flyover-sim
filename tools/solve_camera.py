"""Pre-bake camera framing solver (plan F6.1).

Pure NumPy. Places a featured subject inside the vertical safe window
(y 420..1480 px, x at most 890 px on a 1080x1920 frame, clear of the
cards above and the Reels icon stack at right) and prints ready to
paste camera keyframes. Runs in well under 0.2 s, so framing is solved
before any Blender preview pass.

Example:
  python tools/solve_camera.py --radius 1.0 --fill 0.6 --name ic1101
"""

from __future__ import annotations

import argparse
import math

import numpy as np

FRAME_W = 1080
FRAME_H = 1920
SAFE_X_MAX = 890
SAFE_Y_MIN = 420
SAFE_Y_MAX = 1480


def fov_y_deg(fov_x_deg: float = 37.3, aspect: float = 1080 / 1920) -> float:
    """Vertical field of view from horizontal, aspect = width/height."""
    return math.degrees(2.0 * math.atan(math.tan(math.radians(fov_x_deg) / 2.0) / aspect))


def solve_camera_distance(subject_radius_units: float, fov_x_deg: float = 37.3,
                          fill_frac: float = 0.6,
                          aspect: float = 1080 / 1920) -> float:
    """Distance so the subject diameter fills fill_frac of frame width.

    Also checked against frame height: if the subject would overflow
    the safe vertical window, distance grows until it fits there too.
    """
    if subject_radius_units <= 0:
        raise ValueError("subject_radius_units must be positive")
    if not 0.0 < fill_frac <= 1.0:
        raise ValueError("fill_frac must be in (0, 1]")
    tan_half_x = math.tan(math.radians(fov_x_deg) / 2.0)
    dist_w = subject_radius_units / (fill_frac * tan_half_x)
    # Safe vertical window is 1060 of 1920 px; keep diameter inside it.
    safe_frac_y = (SAFE_Y_MAX - SAFE_Y_MIN) / FRAME_H
    tan_half_y = tan_half_x / aspect
    dist_h = subject_radius_units / (safe_frac_y * tan_half_y)
    return float(max(dist_w, dist_h))


def subject_radius_px(subject_radius_units: float, distance: float,
                      fov_x_deg: float = 37.3) -> float:
    """On-screen subject radius in pixels at a camera distance."""
    half_w_units = distance * math.tan(math.radians(fov_x_deg) / 2.0)
    return float(subject_radius_units / half_w_units * (FRAME_W / 2.0))


def screen_uv(x_px: float, y_px: float) -> tuple[float, float]:
    """Pixel position (origin top left) to UV (origin bottom left)."""
    return (x_px / FRAME_W, 1.0 - y_px / FRAME_H)


def place_subject(radius_px: float, center_x: float = 445.0,
                  center_y: float = 950.0) -> dict:
    """Clamp a subject center so the whole subject sits in the safe window.

    Center x is capped so the right edge stays at or left of 890 px.
    Center y keeps top and bottom inside 420..1480 px. If the subject
    is too large for the window, it centers and flags fits=False.
    """
    fits_x = 2.0 * radius_px <= SAFE_X_MAX
    fits_y = 2.0 * radius_px <= (SAFE_Y_MAX - SAFE_Y_MIN)
    if fits_x:
        cx = float(np.clip(center_x, radius_px, SAFE_X_MAX - radius_px))
    else:
        cx = SAFE_X_MAX / 2.0
    if fits_y:
        cy = float(np.clip(center_y, SAFE_Y_MIN + radius_px,
                           SAFE_Y_MAX - radius_px))
    else:
        cy = (SAFE_Y_MIN + SAFE_Y_MAX) / 2.0
    u, v = screen_uv(cx, cy)
    return {
        "center_x_px": cx,
        "center_y_px": cy,
        "radius_px": float(radius_px),
        "screen_uv": [u, v],
        "fits_safe_window": bool(fits_x and fits_y),
    }


def solve_framing(subject_radius_units: float, fov_x_deg: float = 37.3,
                  fill_frac: float = 0.6, aspect: float = 1080 / 1920,
                  center_x: float = 445.0, center_y: float = 950.0) -> dict:
    """Distance plus safe placement for one subject."""
    dist = solve_camera_distance(subject_radius_units, fov_x_deg,
                                 fill_frac, aspect)
    r_px = subject_radius_px(subject_radius_units, dist, fov_x_deg)
    placed = place_subject(r_px, center_x, center_y)
    return {
        "camera_distance_units": dist,
        "fov_x_deg": fov_x_deg,
        "fov_y_deg": fov_y_deg(fov_x_deg, aspect),
        "fill_frac": fill_frac,
        **placed,
    }


def camera_keyframes_yaml(name: str, subject_radius_units: float,
                          t_sec: float = 0.0, fov_x_deg: float = 37.3,
                          fill_frac: float = 0.6) -> str:
    """Ready to paste camera.keyframes YAML snippet for one subject."""
    f = solve_framing(subject_radius_units, fov_x_deg, fill_frac)
    u, v = f["screen_uv"]
    lines = [
        "camera:",
        "  keyframes:",
        f"    - t_sec: {t_sec:.2f}",
        f"      subject: {name}",
        f"      distance_units: {f['camera_distance_units']:.4f}",
        f"      screen_uv: [{u:.4f}, {v:.4f}]",
        f"      subject_radius_px: {f['radius_px']:.1f}",
        f"      fits_safe_window: {str(f['fits_safe_window']).lower()}",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--radius", type=float, required=True,
                    help="subject radius in scene units")
    ap.add_argument("--fill", type=float, default=0.6,
                    help="fraction of frame width the diameter should fill")
    ap.add_argument("--fov-x", type=float, default=37.3)
    ap.add_argument("--name", default="subject")
    ap.add_argument("--t-sec", type=float, default=0.0)
    args = ap.parse_args(argv)
    print(camera_keyframes_yaml(args.name, args.radius, args.t_sec,
                                args.fov_x, args.fill), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
