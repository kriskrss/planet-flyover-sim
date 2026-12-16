"""Pinned cosmic structure records for ``cosmic_zoom_v1`` actors.

Rig v3 Phase 3, feature F3.2. The numbers live in
``data/cosmic_structures_pinned.json`` with a citation on every record.
This module loads and validates that file, and owns the plain-language
disclosure strings that decision D7 requires whenever an analytic
boundary shell or a seeded filament tracer is drawn:

- Named structures carry pinned, cited physical extents (heliopause
  121 AU, Fermi Bubbles 50,000 ly tip to tip, M31 at 2.54 Mly), and
  the galactic shells keep their published size ratios to the Milky
  Way disk. Display radii are compressed between nested scales.
- The surfaces drawn for them are analytic shells, not telescope
  images, and the caption and SCRIPT.md must say so.
- Local Group directions are schematic and galaxy disks are enlarged
  relative to their separations; both facts are disclosed.
- The Cosmic Web network is seeded schematic, nodes included. It is
  not a map of named superclusters and must be disclosed as such.

Gate A checks that the disclosure for every actor kind used in a spec
appears in the film SCRIPT.md. ``disclosure_text`` is the single source
of those strings so the gate and the caption can never drift apart.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

#: Default pinned data location, relative to the repo root.
PINNED_PATH = Path(__file__).resolve().parent.parent / "data" / "cosmic_structures_pinned.json"

#: Actor kinds this module knows how to disclose.
ACTOR_KINDS = (
    "heliosphere_shell",
    "galactic_structure",
    "local_group_field",
    "cosmic_web_filament",
)

_DISCLOSURES: dict[str, str] = {
    "heliosphere_shell": (
        "The heliosphere shell is a drawn boundary surface at the measured "
        "Voyager crossing distances (termination shock about 85 to 94 AU, "
        "heliopause about 121 AU). It is not a photograph, and the real "
        "boundary moves with the solar wind. Its display radius is "
        "compressed against the galactic structures around it."
    ),
    "galactic_structure": (
        "The Radcliffe Wave, Fermi Bubbles, and eROSITA shells are drawn "
        "analytic surfaces scaled to keep their published size ratios to "
        "the Milky Way disk (Alves et al. 2020; Su, Slatyer and Finkbeiner "
        "2010; Predehl et al. 2020). They are not telescope images of "
        "those structures."
    ),
    "local_group_field": (
        "Local Group galaxy distances and diameters come from pinned "
        "catalogue records (McConnachie 2012; NASA/IPAC Extragalactic "
        "Database), but their directions on screen are schematic, not sky "
        "positions. Galaxy disks are enlarged tenfold relative to their "
        "separations so they read on a phone, and the smallest galaxies "
        "use a minimum marker size. Each galaxy is drawn as a schematic "
        "disk or cloud, not as a photograph."
    ),
    "cosmic_web_filament": (
        "The cosmic web on screen is a seeded schematic network, nodes "
        "included, not a map of named superclusters. Its filaments are "
        "drawn to show the shape of the cosmic web at Laniakea scale "
        "(Tully et al. 2014; Cosmicflows-4). They are not mapped "
        "individual galaxies or catalogue positions."
    ),
}


def disclosure_text(actor_kind: str) -> str:
    """Plain-language D7 disclosure for one actor kind.

    Raises ``ValueError`` for an unknown kind so a new actor can never
    ship without a disclosure string.
    """
    try:
        return _DISCLOSURES[actor_kind]
    except KeyError:
        raise ValueError(
            f"no disclosure text for actor kind {actor_kind!r}; "
            f"known kinds: {', '.join(ACTOR_KINDS)}"
        ) from None


@lru_cache(maxsize=4)
def _load_cached(path_str: str) -> dict[str, Any]:
    with open(path_str, encoding="utf-8") as fh:
        return json.load(fh)


def load_cosmic_structures(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the pinned cosmic structure records.

    Returns the parsed JSON dict with ``structures`` and ``local_group``
    keys. Validation is deliberately strict about the fields the gates
    read: every structure and galaxy record must carry a citation, and
    every galaxy must carry distance and diameter, so a hand edit that
    drops provenance fails here instead of on screen.
    """
    pinned = Path(path) if path is not None else PINNED_PATH
    data = _load_cached(str(pinned))

    structures = data.get("structures")
    if not isinstance(structures, dict) or not structures:
        raise ValueError(f"{pinned}: missing or empty 'structures' mapping")
    for name, record in structures.items():
        if not record.get("citation"):
            raise ValueError(f"{pinned}: structure {name!r} has no citation")
        kind = record.get("actor_kind")
        if kind not in ACTOR_KINDS:
            raise ValueError(
                f"{pinned}: structure {name!r} has unknown actor_kind {kind!r}"
            )

    galaxies = data.get("local_group")
    if not isinstance(galaxies, list) or len(galaxies) < 12:
        raise ValueError(f"{pinned}: 'local_group' must list at least 12 galaxies")
    for galaxy in galaxies:
        for field in ("name", "distance_ly", "distance_mly", "diameter_ly", "citation"):
            if field not in galaxy or galaxy[field] in (None, ""):
                raise ValueError(
                    f"{pinned}: galaxy {galaxy.get('name', '?')!r} missing {field!r}"
                )
        if float(galaxy["diameter_ly"]) <= 0.0:
            raise ValueError(f"{pinned}: galaxy {galaxy['name']!r} diameter must be positive")
        if float(galaxy["distance_ly"]) < 0.0:
            raise ValueError(f"{pinned}: galaxy {galaxy['name']!r} distance must be non-negative")

    return data


def get_structure(name: str, path: str | Path | None = None) -> dict[str, Any]:
    """One pinned structure record by name, for example ``fermi_bubbles``."""
    structures = load_cosmic_structures(path)["structures"]
    try:
        return structures[name]
    except KeyError:
        raise KeyError(
            f"unknown cosmic structure {name!r}; known: {', '.join(sorted(structures))}"
        ) from None


def local_group_galaxies(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Pinned Local Group and nearby galaxy records, home galaxy first.

    Includes nearby-group anchors beyond the Local Group (Centaurus A,
    M81, M87); the field builder filters to true members.
    """
    return list(load_cosmic_structures(path)["local_group"])


def get_galaxy(name: str, path: str | Path | None = None) -> dict[str, Any]:
    """One pinned galaxy record by name, for example ``M31``."""
    for galaxy in local_group_galaxies(path):
        if galaxy["name"] == name:
            return galaxy
    raise KeyError(f"unknown galaxy {name!r}")
