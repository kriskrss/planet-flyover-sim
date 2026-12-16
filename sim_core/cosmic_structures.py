"""Pinned cosmic structure records.

Implementation lives in blender_kit.cosmic_data so Blender builders
can use it without importing sim_core.
"""

from blender_kit.cosmic_data import ACTOR_KINDS  # noqa: F401
from blender_kit.cosmic_data import (  # noqa: F401
    disclosure_text,
    _load_cached,
    load_cosmic_structures,
    get_structure,
    local_group_galaxies,
    get_galaxy,
)
