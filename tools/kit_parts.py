"""Draw every ready-made part once: references/kit-parts.jpg."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

from sim_core.kerr_raytracer_mlx import KerrRaytracerMLX
from sim_core.kit_scene_render import KitRenderer
from sim_core.spec_schema import FilmSpec


def shot(raw: dict, bodies: list[dict], dist: float, elev: float, target: str, **extra):
    d = copy.deepcopy(raw)
    d["actors"][0] = {"id": "kit", "kind": "kit_scene", "samples": 4, "bodies": bodies, **extra}
    d["camera"]["keyframes"] = [
        {"t_sec": t, "target": target, "dist": dist, "elev_deg": elev,
         "azim_deg": -90.0 + 3 * t, "screen_uv": [0.5, 0.5]} for t in (0.0, 30.0)]
    return FilmSpec.model_validate(d)


def main() -> None:
    raw = yaml.safe_load(Path("films/starter-kit-scene/spec.yaml").read_text())
    one = lambda look, r=1.0, **k: {"name": look, "look": look, "radius": r, **k}  # noqa: E731
    shots = [(x, [one(x)], 7.5, 14.0, x, {"studio_light": True}) for x in (
        "sun", "white_dwarf", "red_giant", "black_hole", "mercury", "venus", "earth", "mars",
        "jupiter", "saturn", "uranus", "neptune")]
    shots[1] = ("white_dwarf", [one("white_dwarf", 0.4)], 9.0, 14.0, "white_dwarf", {})
    shots[3] = ("black_hole", [one("black_hole", 0.5)], 14.0, 14.0, "black_hole", {})
    shots.append(("grid: true", [
        one("sun", 2.0, well_depth=4.0),
        one("earth", 0.8, well_depth=1.0, trail_sec=6.0,
            orbit={"around": "sun", "radius": 8.0, "period_sec": 20.0, "phase_deg": 200.0}),
        one("black_hole", 1.0, at=[11.0, 16.0, 0.0], well_depth=12.0)],
        38.0, 30.0, "sun", {"grid": True}))
    shots.append(("backdrop: galaxy, drift, trails", [
        one("sun", 1.0, drift=[0.6, 0.2, 0.0], trail_sec=12.0),
        one("neptune", 0.45, trail_sec=12.0,
            orbit={"around": "sun", "radius": 3.6, "period_sec": 7.0, "tilt_deg": 50.0})],
        16.0, 18.0, "sun", {"backdrop": "galaxy"}))
    rt, tiles = KerrRaytracerMLX(), []
    for name, bodies, dist, elev, target, extra in shots:
        spec = shot(raw, bodies, dist, elev, target, **extra)
        img = Image.fromarray(KitRenderer(spec, spec.actors[0], 540, 960, rt).frame(
            12.0, 0.4 / 30, 1, 1.0)).resize((270, 480), Image.Resampling.LANCZOS)
        ImageDraw.Draw(img).text((8, 8), name, fill=(255, 220, 90))
        tiles.append(np.asarray(img))
    out = Path("references/kit-parts.jpg")
    out.parent.mkdir(exist_ok=True)
    Image.fromarray(np.vstack([np.hstack(tiles[:7]), np.hstack(tiles[7:])])).save(out, quality=88)
    print(out)


if __name__ == "__main__":
    main()
