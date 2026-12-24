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
from tools.preflight import with_text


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
    moon = lambda name, look, r, period, **k: one(  # noqa: E731
        look, 0.16, trail_sec=0.8 * period, minor=True,
        orbit={"around": "saturn", "radius": r, "period_sec": period, "tilt_deg": 8.0}, **k
        ) | {"name": name}
    shots.append(("tag, ahead_sec, oval orbit", [
        one("saturn", 1.0, axis_deg=[8.0, 0.0], tag={"text": "Saturn"}),
        moon("Titan", "titan", 5.0, 9.0, ahead_sec=4.0, tag={"note": "Its largest moon"}),
        one("callisto", 0.12, minor=True, trail_sec=10.0, orbit={
            "around": "saturn", "radius": 6.5, "period_sec": 14.0, "eccentricity": 0.5,
            "tilt_deg": 30.0, "phase_deg": 60.0})], 22.0, 26.0, "saturn",
        {"studio_light": True}))
    shots.append(("swarms", [one("saturn", 1.0, axis_deg=[8.0, 0.0])], 90.0, 32.0, "saturn", {
        "studio_light": True, "swarms": [{
            "name": "Moons", "around": "saturn", "count": 200, "radius": [8, 26],
            "period_sec": 25.0, "eccentricity": [0.1, 0.45], "tilt_deg": [0, 40],
            "trail_sec": 7.0}]}))
    shots.append(("belts", [one("sun", 1.0)], 30.0, 24.0, "sun", {
        "belts": [{"around": "sun", "radius": [6.0, 8.0]}]}))
    shots.append(("backdrop: milky_way", [one("jupiter")], 9.0, 10.0, "jupiter", {
        "studio_light": True, "backdrop": "milky_way", "milky_way_deg": [125.0, 58.0]}))
    shots += [(x, [one(x)], 7.5, 14.0, x, {"studio_light": True}) for x in (
        "moon", "io", "europa", "ganymede", "callisto", "enceladus", "titan")]
    raw["hud"]["max_callouts"] = 3
    raw["hud"].pop("live_counter", None)
    # No caption at 12 s, the moment every picture is taken.
    raw["hud"]["minimal_beats"] = [
        b for b in raw["hud"]["minimal_beats"] if not b["u_start"] <= 0.4 <= b["u_end"]]
    rt, tiles = KerrRaytracerMLX(), []
    for name, bodies, dist, elev, target, extra in shots:
        spec = shot(raw, bodies, dist, elev, target, **extra)
        view = KitRenderer(spec, spec.actors[0], 540, 960, rt)
        img = Image.fromarray(with_text(
            view.frame(12.0, 0.4 / 30, 1, 1.0), spec, 12.0, {}, {}, view.anchors(12.0))).resize((270, 480), Image.Resampling.LANCZOS)
        ImageDraw.Draw(img).text((8, 8), name, fill=(255, 220, 90))
        tiles.append(np.asarray(img))
    out = Path("references/kit-parts.jpg")
    out.parent.mkdir(exist_ok=True)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 9)
    Image.fromarray(np.vstack([np.hstack(tiles[i:i + 9]) for i in range(0, len(tiles), 9)])
                    ).save(out, quality=88)
    print(out)


if __name__ == "__main__":
    main()
