"""Rig v6 Phase 2 truth: halo, star surface, black hole, galaxy display.

Pure stdlib. No Blender, no astropy. This module is the single source
the Phase 2 builders and gates read, so the drawn object and the card
text cannot drift apart:

- Milky Way halo: pinned record in data/milky_way_halo_pinned.json.
  The edge is a virial radius, about 950,000 ly for display, with the
  measured range kept in the record. No bare 1,000,000 ly claim.
  Stellar halo density falls as a broken power law; the outer slope
  is a range, 4.6 to 6.0, never one exact exponent on screen.
- Stars: limb darkening, granulation scale, corona shell policy, and
  the glare and Milky Way band caps from the Phase 2 proposal. These
  are display parameters anchored to the pinned Teff, not per-star
  measurements. Anything capped or exaggerated says so in its dict.
- Black holes: Schwarzschild shadow, photon ring, ISCO, normalized
  Shakura-Sunyaev disc temperature ramp, Doppler beaming ratio, and
  the lensing arch. No absolute disc temperature: the accretion rate
  is not pinned per rung, so the ramp stays normalized. Jets and
  dust torus are drawn only on M87* and TON 618, each with a
  citation. Dormant rungs and Sgr A* get no jet. The policy is
  fail-closed: an unlisted name gets no jet.
- Galaxies: luminous spiral display parameters by morphology, so a
  barred spiral stops rendering as a flat cream oval. Ellipticals
  get no arms and no dust lane.

Truth keys returned by halo_truth_summary, star_ladder_truth_summary,
and black_hole_ladder_truth_summary match the packaging claims in
the three Phase 2 proof specs. The bake merge for the halo keys is
integration work outside this module; the keys and values are fixed
here so that merge is a dict update, not a redesign.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from sim_core.scale_journey import ladder_rungs, range_truth_value, rung_size
from sim_core.stellar_color import blackbody_linear_rgb, clamp_teff

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HALO_PATH = DATA_DIR / "milky_way_halo_pinned.json"

PC_TO_LY = 3.261563777
KPC_TO_LY = 1000.0 * PC_TO_LY
LIGHT_DAY_KM = 299792.458 * 86400.0

# Proposal caps: Milky Way band is opt-in and faint; star glare is
# awe films only and sits before the HUD so cards stay readable.
MILKY_WAY_BAND_PEAK_LUMA_MAX = 0.045
STAR_GLARE_MAX_STRENGTH = 0.35


def _check_range(name: str, value: Any) -> tuple[float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"halo record {name} must be a [low, high] pair")
    low, high = float(value[0]), float(value[1])
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        raise ValueError(f"halo record {name} must be positive and ascending")
    return low, high


def load_halo_record(path: str | Path | None = None) -> dict:
    """Load and validate the pinned Milky Way halo record.

    Validation is the definition trap guard: a record without a
    virial definition, a display value outside its own measured
    range, or a single exact stellar slope fails here, before any
    card can print it.
    """
    p = Path(path) if path is not None else HALO_PATH
    with p.open(encoding="utf-8") as fh:
        data = json.load(fh)
    mw = data.get("milky_way") or {}
    for key in ("disk_diameter_ly", "virial_radius_kpc",
                "virial_radius_range_kpc", "virial_definition",
                "virial_citation", "halo_edge_radius_kpc",
                "halo_edge_radius_range_kpc", "halo_edge_citation",
                "display_radius_ly", "display_text"):
        if key not in mw:
            raise ValueError(f"halo record milky_way missing {key!r}")
    if "virial" not in str(mw["virial_definition"]).lower():
        raise ValueError("halo record virial_definition must name the definition")
    virial_low, virial_high = _check_range(
        "virial_radius_range_kpc", mw["virial_radius_range_kpc"])
    edge_low, edge_high = _check_range(
        "halo_edge_radius_range_kpc", mw["halo_edge_radius_range_kpc"])
    if not virial_low <= float(mw["virial_radius_kpc"]) <= virial_high:
        raise ValueError("virial_radius_kpc outside its pinned range")
    if not edge_low <= float(mw["halo_edge_radius_kpc"]) <= edge_high:
        raise ValueError("halo_edge_radius_kpc outside its pinned range")
    display_ly = float(mw["display_radius_ly"])
    edge_ly = float(mw["halo_edge_radius_kpc"]) * KPC_TO_LY
    if abs(display_ly - edge_ly) / edge_ly > 0.02:
        raise ValueError(
            f"display_radius_ly {display_ly:g} is not the rounded "
            f"halo edge {edge_ly:g} ly")
    if display_ly >= 1_000_000.0:
        raise ValueError("display_radius_ly must stay under a bare 1M claim")
    stellar = data.get("stellar_halo") or {}
    for key in ("break_radius_kpc", "inner_slope", "outer_slope_range",
                "flattening_q", "citation"):
        if key not in stellar:
            raise ValueError(f"halo record stellar_halo missing {key!r}")
    _check_range("outer_slope_range", stellar["outer_slope_range"])
    if not 0.0 < float(stellar["flattening_q"]) <= 1.0:
        raise ValueError("stellar_halo flattening_q must be in (0, 1]")
    andromeda = data.get("andromeda") or {}
    for key in ("distance_ly", "diameter_ly", "citation"):
        if key not in andromeda:
            raise ValueError(f"halo record andromeda missing {key!r}")
    return data


def halo_truth_summary(record: dict | None = None) -> dict[str, Any]:
    """Truth keys for the milky-way-halo-to-andromeda claims.

    Range values are {min, max} dicts, the shape Gate A2 already
    reads, so a claim on a range needs range wording in its label.
    """
    data = record if record is not None else load_halo_record()
    mw = data["milky_way"]
    stellar = data["stellar_halo"]
    andromeda = data["andromeda"]
    virial_ly = float(mw["virial_radius_kpc"]) * KPC_TO_LY
    edge_ly = float(mw["halo_edge_radius_kpc"]) * KPC_TO_LY
    disk_ly = float(mw["disk_diameter_ly"])
    slope_low, slope_high = (float(v) for v in stellar["outer_slope_range"])
    return {
        "milky_way_disk_diameter_ly": disk_ly,
        "milky_way_halo_virial_radius_kpc": float(mw["virial_radius_kpc"]),
        "milky_way_halo_virial_radius_ly": virial_ly,
        "milky_way_halo_virial_radius_range_ly": {
            "min": float(mw["virial_radius_range_kpc"][0]) * KPC_TO_LY,
            "max": float(mw["virial_radius_range_kpc"][1]) * KPC_TO_LY,
        },
        "milky_way_halo_edge_radius_kpc": float(mw["halo_edge_radius_kpc"]),
        "milky_way_halo_edge_radius_ly": edge_ly,
        "milky_way_halo_edge_radius_range_ly": {
            "min": float(mw["halo_edge_radius_range_kpc"][0]) * KPC_TO_LY,
            "max": float(mw["halo_edge_radius_range_kpc"][1]) * KPC_TO_LY,
        },
        "milky_way_halo_display_radius_ly": float(mw["display_radius_ly"]),
        "milky_way_halo_to_disk_diameter_ratio": 2.0 * edge_ly / disk_ly,
        "stellar_halo_break_radius_kpc": float(stellar["break_radius_kpc"]),
        "stellar_halo_break_radius_ly":
            float(stellar["break_radius_kpc"]) * KPC_TO_LY,
        "stellar_halo_outer_slope_range": {"min": slope_low, "max": slope_high},
        "andromeda_distance_ly": float(andromeda["distance_ly"]),
        "andromeda_diameter_ly": float(andromeda["diameter_ly"]),
        "halo_edge_to_andromeda_frac":
            edge_ly / float(andromeda["distance_ly"]),
    }


def stellar_halo_density_ratio(
    radius_kpc: float, record: dict | None = None
) -> tuple[float, float]:
    """Stellar halo density at radius, relative to the break radius.

    Returns (low, high) from the pinned outer slope range. Inside
    the break both bounds use the inner slope and agree. The range
    is the point: at 100 kpc the two slopes differ by an order of
    magnitude, and a single drawn falloff must pick inside it.
    """
    if radius_kpc <= 0.0 or not math.isfinite(radius_kpc):
        raise ValueError(f"radius_kpc must be positive, got {radius_kpc!r}")
    data = record if record is not None else load_halo_record()
    stellar = data["stellar_halo"]
    break_kpc = float(stellar["break_radius_kpc"])
    ratio = float(radius_kpc) / break_kpc
    if ratio <= 1.0:
        value = ratio ** (-float(stellar["inner_slope"]))
        return value, value
    slope_low, slope_high = (float(v) for v in stellar["outer_slope_range"])
    return ratio ** (-slope_high), ratio ** (-slope_low)


def halo_scene_radii(
    scene_radius: float = 11.0, record: dict | None = None
) -> dict[str, float]:
    """Scene radii for the halo film at a local-group field radius.

    scene_radius is where Andromeda sits (the local_group_field
    convention). Disk radii carry the pinned tenfold exaggeration;
    the halo edge and the Andromeda separation are true scale
    against each other. Camera hero_radius_units for the proof spec
    is disk_radius_units from this dict.
    """
    if scene_radius <= 0.0:
        raise ValueError("scene_radius must be positive")
    data = record if record is not None else load_halo_record()
    summary = halo_truth_summary(data)
    exaggeration = float(
        (data.get("display_scaling") or {}).get(
            "local_group_disk_exaggeration", 10.0))
    per_ly = float(scene_radius) / summary["andromeda_distance_ly"]
    return {
        "scene_radius": float(scene_radius),
        "disk_radius_units":
            0.5 * summary["milky_way_disk_diameter_ly"] * exaggeration * per_ly,
        "disk_radius_true_units":
            0.5 * summary["milky_way_disk_diameter_ly"] * per_ly,
        "halo_edge_radius_units":
            summary["milky_way_halo_edge_radius_ly"] * per_ly,
        "andromeda_distance_units": float(scene_radius),
        "andromeda_radius_units":
            0.5 * summary["andromeda_diameter_ly"] * exaggeration * per_ly,
        "disk_exaggeration": exaggeration,
    }


# --- Stars -----------------------------------------------------------------

# Linear limb-darkening coefficient u by Teff, visible band, display
# anchors: cool stars darken more at the limb, hot stars less. The
# builder interpolates in log Teff. Not a per-star measurement.
_LIMB_DARKENING_ANCHORS = (
    (2500.0, 0.85), (3600.0, 0.78), (4800.0, 0.68), (5778.0, 0.60),
    (7500.0, 0.48), (10000.0, 0.36), (20000.0, 0.24), (45000.0, 0.16),
)
# Solar granule about 1,000 km against a 695,700 km radius. Drawn
# cells are floored so granulation reads on a phone; the dict flags
# the exaggeration instead of hiding it.
_GRANULE_TRUE_FRAC_SUN = 1000.0 / 695700.0
_GRANULE_DISPLAY_MIN_FRAC = 0.015
_GRANULE_DISPLAY_MAX_FRAC = 0.08

_CORONA_MORPHOLOGIES = frozenset({"main_sequence", "red_dwarf"})
_EXTENDED_ATMOSPHERE_MORPHOLOGIES = frozenset(
    {"red_giant", "red_supergiant", "blue_supergiant"})


def limb_darkening_u(teff_k: float) -> float:
    """Linear limb-darkening coefficient for a display star surface."""
    teff = clamp_teff(teff_k)
    anchors = _LIMB_DARKENING_ANCHORS
    if teff <= anchors[0][0]:
        return anchors[0][1]
    if teff >= anchors[-1][0]:
        return anchors[-1][1]
    for (t0, u0), (t1, u1) in zip(anchors, anchors[1:]):
        if t0 <= teff <= t1:
            w = (math.log(teff) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return u0 + (u1 - u0) * w
    return anchors[-1][1]  # pragma: no cover


def star_surface_truth(
    teff_k: float,
    radius_rsun: float | None = None,
    morphology: str = "main_sequence",
) -> dict[str, Any]:
    """HDR star surface display parameters for one pinned star.

    Emission strength scales with Teff against the Sun and is capped
    so a 45,000 K cap color does not blow out the card contrast
    gate. A pulsar gets no corona shell and no granulation floor
    claim: its surface is not a granulating photosphere.
    """
    teff = clamp_teff(teff_k)
    morph = str(morphology or "main_sequence")
    granule_true = _GRANULE_TRUE_FRAC_SUN
    if radius_rsun is not None and float(radius_rsun) > 0.0:
        # Same physical granule size against a larger radius is a
        # smaller fraction; supergiant cells are larger in truth,
        # which is why the display floor exists and is flagged.
        granule_true = _GRANULE_TRUE_FRAC_SUN / float(radius_rsun)
    granule_display = min(
        max(granule_true, _GRANULE_DISPLAY_MIN_FRAC),
        _GRANULE_DISPLAY_MAX_FRAC)
    corona = morph in _CORONA_MORPHOLOGIES
    extended = morph in _EXTENDED_ATMOSPHERE_MORPHOLOGIES
    return {
        "teff_k": float(teff_k),
        "teff_render_k": teff,
        "teff_capped": float(teff_k) > teff,
        "linear_rgb": blackbody_linear_rgb(teff),
        "limb_darkening_u": limb_darkening_u(teff),
        "emission_strength": min(6.0, max(0.8, (teff / 5778.0) ** 1.5)),
        "granulation_cell_frac_true": granule_true,
        "granulation_cell_frac_display": granule_display,
        "granulation_exaggerated": granule_display > granule_true * 1.5,
        "corona_shell": corona,
        "corona_radius_frac": 1.18 if corona else 0.0,
        "corona_strength": 0.22 if corona else 0.0,
        "extended_atmosphere_shell": extended,
        "extended_atmosphere_radius_frac": 1.35 if extended else 0.0,
        "morphology": morph,
    }


def star_glare_truth(awe_film: bool, strength: float = 0.25) -> dict[str, Any]:
    """Star glare policy: awe films only, capped, before the HUD."""
    if not awe_film:
        return {"enabled": False, "strength": 0.0,
                "reason": "glare is opt-in for awe films only"}
    capped = min(max(float(strength), 0.0), STAR_GLARE_MAX_STRENGTH)
    return {"enabled": capped > 0.0, "strength": capped,
            "before_hud": True, "capped": capped < float(strength)}


def milky_way_band_truth(enabled: bool, peak_luma: float = 0.04) -> dict[str, Any]:
    """Milky Way band policy: opt-in, peak luma at or under the cap."""
    if not enabled:
        return {"enabled": False, "peak_luma": 0.0}
    capped = min(max(float(peak_luma), 0.0), MILKY_WAY_BAND_PEAK_LUMA_MAX)
    return {"enabled": True, "peak_luma": capped,
            "capped": capped < float(peak_luma)}


def star_ladder_truth_summary() -> dict[str, Any]:
    """Truth keys for the star-types-ladder claims, from the ladder."""
    rungs = ladder_rungs("stars")
    sizes = [rung_size(r) for r in rungs]
    first = range_truth_value(rungs[0])
    last = range_truth_value(rungs[-1])
    ratio_range = None
    if isinstance(last, dict) and isinstance(first, dict):
        ratio_range = {"min": last["min"] / first["max"],
                       "max": last["max"] / first["min"]}
    return {
        "stars_rung_count": len(rungs),
        "stars_first_rung_name": rungs[0]["name"],
        "stars_last_rung_name": rungs[-1]["name"],
        "stars_first_rung_size": first,
        "stars_last_rung_size": last,
        "stars_size_ratio": float(max(sizes) / min(sizes)),
        "stars_size_ratio_range": ratio_range,
    }


# --- Black holes -----------------------------------------------------------

# Schwarzschild geometry in Schwarzschild radii. Spin is not pinned
# per rung, so the drawn geometry stays Schwarzschild and SCRIPT.md
# says so. Shadow radius 2.598 r_s is the bake convention.
SHADOW_RADIUS_RS = 3.0 * math.sqrt(3.0) / 2.0
PHOTON_RING_RADIUS_RS = SHADOW_RADIUS_RS
ISCO_RADIUS_RS = 3.0
_RS_KM_PER_MSUN = (
    2.0 * 6.67430e-11 * 1.98847e30 / 299792458.0 ** 2 / 1000.0)

# Jets and dust torus: drawn only where cited. Every other ladder
# rung, dormant or quiescent or accreting, draws neither. That is a
# film policy, not a claim that no other rung has a jet in nature;
# Cygnus X-1 does. SCRIPT.md states the policy in those words.
_JET_CITATIONS = {
    "M87*": (
        "Event Horizon Telescope Collaboration 2019, ApJ 875, L6 "
        "(mass and shadow); the M87 relativistic jet is the classic "
        "kiloparsec-scale jet from an active nucleus"),
    "TON 618": (
        "Shemmer et al. 2004, ApJ 614, L81; Ge et al. 2019, ApJ 871, "
        "144 (ultraluminous quasar, active nucleus)"),
}
_DORMANT_NAMES = frozenset({"Gaia BH1", "Gaia BH2", "VFTS 243"})
_JET_ALIASES = {"m87": "M87*", "messier 87*": "M87*", "ton618": "TON 618"}


def jet_policy(name: str) -> dict[str, Any]:
    """Whether a jet and dust torus may be drawn on this black hole."""
    key = " ".join(str(name).strip().split())
    key = _JET_ALIASES.get(key.lower(), key)
    if key in _JET_CITATIONS:
        return {"name": key, "jet_drawn": True, "dust_torus_drawn": True,
                "active": True, "citation": _JET_CITATIONS[key]}
    dormant = key in _DORMANT_NAMES
    return {
        "name": key, "jet_drawn": False, "dust_torus_drawn": False,
        "active": False, "dormant": dormant,
        "reason": ("dormant black hole: no jet, no bright disc"
                   if dormant else
                   "not on the cited active list (M87*, TON 618): "
                   "no jet drawn"),
    }


def shadow_diameter_km(mass_msun: float) -> float:
    """Shadow diameter for a mass, bake convention 2 * 2.598 r_s."""
    if mass_msun <= 0.0 or not math.isfinite(mass_msun):
        raise ValueError(f"mass_msun must be positive, got {mass_msun!r}")
    return 2.0 * SHADOW_RADIUS_RS * _RS_KM_PER_MSUN * float(mass_msun)


def disc_temperature_norm(radius_rs: float) -> float:
    """Shakura-Sunyaev disc temperature, normalized to its peak.

    T(r) proportional to r^-3/4 (1 - sqrt(r_in / r))^1/4 with
    r_in at the ISCO. Peak sits at 49/36 r_in. Inside the ISCO the
    thin disc does not exist and the value is 0. Normalized only:
    absolute temperature needs an accretion rate the ladder does
    not pin.
    """
    r = float(radius_rs)
    if r <= ISCO_RADIUS_RS:
        return 0.0

    def profile(x: float) -> float:
        return x ** -0.75 * (1.0 - math.sqrt(ISCO_RADIUS_RS / x)) ** 0.25

    peak = profile(ISCO_RADIUS_RS * 49.0 / 36.0)
    return profile(r) / peak


def disc_orbital_beta(radius_rs: float) -> float:
    """Orbital speed over c for a circular Schwarzschild orbit.

    beta = sqrt(r_s / (2 (r - r_s))) in r_s units, measured by a
    static observer. 0.5 at the ISCO.
    """
    r = float(radius_rs)
    if r <= 1.5:
        raise ValueError(
            "radius_rs must be outside the photon sphere "
            "(1.5 r_s); beta reaches 1 there")
    return math.sqrt(1.0 / (2.0 * (r - 1.0)))


def doppler_beaming_ratio(radius_rs: float, inclination_deg: float = 72.0) -> float:
    """Approaching over receding disc brightness at one radius.

    Relativistic beaming scales as delta^4. Inclination is the
    drawn disc tilt from face-on; at 0 degrees the ratio is 1.
    """
    beta = disc_orbital_beta(radius_rs)
    mu = math.sin(math.radians(float(inclination_deg)))
    gamma = 1.0 / math.sqrt(1.0 - beta * beta)
    approaching = 1.0 / (gamma * (1.0 - beta * mu))
    receding = 1.0 / (gamma * (1.0 + beta * mu))
    return (approaching / receding) ** 4


def black_hole_truth(name: str, mass_msun: float) -> dict[str, Any]:
    """Display truth for one ladder black hole."""
    policy = jet_policy(name)
    shadow_km = shadow_diameter_km(mass_msun)
    return {
        "name": str(name),
        "mass_msun": float(mass_msun),
        "shadow_radius_rs": SHADOW_RADIUS_RS,
        "shadow_diameter_km": shadow_km,
        "shadow_diameter_light_days": shadow_km / LIGHT_DAY_KM,
        "photon_ring_radius_rs": PHOTON_RING_RADIUS_RS,
        "isco_radius_rs": ISCO_RADIUS_RS,
        # Far-side disc lensed over the shadow: arch crest just
        # outside the shadow radius, strength under the direct disc.
        "lensing_arch_radius_shadow_units": 1.06,
        "lensing_arch_strength": 0.55,
        "disc_temp_peak_radius_rs": ISCO_RADIUS_RS * 49.0 / 36.0,
        "jet_drawn": policy["jet_drawn"],
        "dust_torus_drawn": policy["dust_torus_drawn"],
        "jet_citation": policy.get("citation", ""),
        "dormant": bool(policy.get("dormant", False)),
        "bright_disc_drawn": not bool(policy.get("dormant", False)),
    }


def black_hole_ladder_truth_summary() -> dict[str, Any]:
    """Truth keys for the black-holes-bh1-to-ton618 claims."""
    rungs = ladder_rungs("black_holes")
    sizes = [rung_size(r) for r in rungs]
    last_mass = range_truth_value(rungs[-1])
    if isinstance(last_mass, dict):
        last_shadow = {"min": shadow_diameter_km(last_mass["min"]),
                       "max": shadow_diameter_km(last_mass["max"])}
        last_shadow_ld = {"min": last_shadow["min"] / LIGHT_DAY_KM,
                          "max": last_shadow["max"] / LIGHT_DAY_KM}
    else:
        last_shadow = shadow_diameter_km(sizes[-1])
        last_shadow_ld = last_shadow / LIGHT_DAY_KM
    return {
        "black_holes_rung_count": len(rungs),
        "black_holes_first_rung_name": rungs[0]["name"],
        "black_holes_last_rung_name": rungs[-1]["name"],
        "black_holes_first_rung_size": range_truth_value(rungs[0]),
        "black_holes_last_rung_size": range_truth_value(rungs[-1]),
        "black_holes_size_ratio": float(max(sizes) / min(sizes)),
        "black_holes_first_shadow_diameter_km":
            shadow_diameter_km(sizes[0]),
        "black_holes_last_shadow_diameter_km": last_shadow,
        "black_holes_last_shadow_light_days": last_shadow_ld,
        "black_holes_jet_rungs": [
            r["name"] for r in rungs if jet_policy(r["name"])["jet_drawn"]],
    }


# --- Galaxies --------------------------------------------------------------

_GALAXY_DISPLAY = {
    "barred_spiral": {
        "arms": 2, "pitch_deg": 13.0, "bulge_frac": 0.22,
        "disk_scale_height_frac": 0.045, "dust_lane_alpha": 0.55,
        "young_star_frac": 0.35, "bar_frac": 0.30,
    },
    "spiral": {
        "arms": 2, "pitch_deg": 16.0, "bulge_frac": 0.18,
        "disk_scale_height_frac": 0.045, "dust_lane_alpha": 0.50,
        "young_star_frac": 0.40, "bar_frac": 0.0,
    },
    "irregular_magellanic": {
        "arms": 0, "pitch_deg": 0.0, "bulge_frac": 0.05,
        "disk_scale_height_frac": 0.10, "dust_lane_alpha": 0.20,
        "young_star_frac": 0.55, "bar_frac": 0.0,
    },
    "giant_elliptical_cd": {
        "arms": 0, "pitch_deg": 0.0, "bulge_frac": 0.85,
        "disk_scale_height_frac": 0.35, "dust_lane_alpha": 0.0,
        "young_star_frac": 0.03, "bar_frac": 0.0,
    },
    "dwarf_spheroidal": {
        "arms": 0, "pitch_deg": 0.0, "bulge_frac": 0.60,
        "disk_scale_height_frac": 0.30, "dust_lane_alpha": 0.0,
        "young_star_frac": 0.05, "bar_frac": 0.0,
    },
}


def galaxy_display_truth(morphology: str) -> dict[str, Any]:
    """Luminous galaxy display parameters by pinned morphology.

    Unknown morphology fails loud. A silent fallback to a cream
    oval is the Phase 2 defect this replaces.
    """
    key = str(morphology).strip()
    if key not in _GALAXY_DISPLAY:
        raise ValueError(
            f"unknown galaxy morphology {morphology!r}, "
            f"want one of {sorted(_GALAXY_DISPLAY)}")
    return {"morphology": key, **_GALAXY_DISPLAY[key],
            "luminous_spiral": _GALAXY_DISPLAY[key]["arms"] > 0}
