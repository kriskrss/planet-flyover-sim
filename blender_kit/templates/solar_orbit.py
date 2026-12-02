"""Alias template for solar_orbit sharing the galactic_orbit Blender builder."""

from __future__ import annotations

from blender_kit.templates.galactic_orbit import main, render_galactic_orbit_scene

__all__ = ["render_galactic_orbit_scene", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
