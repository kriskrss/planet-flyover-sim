"""Alias template for gravity_sheet sharing the gravity_grid Blender builder."""

from __future__ import annotations

from blender_kit.templates.gravity_grid import main, render_gravity_grid_scene

__all__ = ["render_gravity_grid_scene", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
