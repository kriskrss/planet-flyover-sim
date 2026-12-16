"""Physics core for Planet Flyover simulation base.

The package init stays light on purpose: Blender's bundled Python has
no astropy, yet Blender-side builders import pure helpers such as
sim_core.stellar_color (Rig v5 single source). Heavy names resolve
lazily through module __getattr__ instead of at package import.
"""
from __future__ import annotations

__all__ = ["PALETTE", "PC_TO_LY", "default_data_dir"]


def __getattr__(name: str):
    if name in __all__:
        from sim_core import constants

        return getattr(constants, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
