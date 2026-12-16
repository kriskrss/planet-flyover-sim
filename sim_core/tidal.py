"""Forced tidal libration and flexing solver (Rig v4 F4.2).

Physical values stay unamplified in truth; any visual amplification
above 1 must carry plain-language disclosure (Gate A rule in the plan).
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TidalBody:
    name: str
    eccentricity: float
    orbital_period_days: float
    radius_km: float
    flex_amplitude_m: float  # radial tidal flex, peak-to-mean, model value
    forced_libration_deg: float  # forced physical libration amplitude, model
    citation: str


EUROPA_TIDAL = TidalBody(
    name="Europa", eccentricity=0.009, orbital_period_days=3.551,
    radius_km=1560.8, flex_amplitude_m=30.0, forced_libration_deg=0.06,
    citation="Moore & Schubert 2000 flex estimate; libration model value",
)
MIMAS_TIDAL = TidalBody(
    name="Mimas", eccentricity=0.0196, orbital_period_days=0.942,
    radius_km=198.2, flex_amplitude_m=3.0, forced_libration_deg=0.9,
    citation="Tajeddine et al. 2014: 6 km surface libration vs 3 km solid prediction",
)


def optical_libration_deg(eccentricity: float, mean_anomaly_rad: float) -> float:
    """Optical libration in longitude, first order: 2e sin(M), in degrees."""
    return math.degrees(2.0 * eccentricity * math.sin(mean_anomaly_rad))


def forced_libration_deg(body: TidalBody, mean_anomaly_rad: float) -> float:
    return body.forced_libration_deg * math.sin(mean_anomaly_rad)


def surface_shift_km(body: TidalBody, mean_anomaly_rad: float) -> float:
    """Unamplified surface shift from forced libration, km."""
    return body.radius_km * math.radians(
        abs(forced_libration_deg(body, mean_anomaly_rad)))


def flex_m(body: TidalBody, mean_anomaly_rad: float) -> float:
    """Radial tidal flex at the sub-primary point, metres.

    Quadrupolar: strongest at pericentre, weakest at apocentre; the
    cos(M) term carries the eccentric-orbit variation.
    """
    return body.flex_amplitude_m * (1.0 + 3.0 * body.eccentricity
                                    * math.cos(mean_anomaly_rad))


def tidal_strain(body: TidalBody, mean_anomaly_rad: float) -> float:
    return flex_m(body, mean_anomaly_rad) / (body.radius_km * 1000.0)


def check_amplification_disclosure(visual_amplification: float,
                                   script_text: str) -> list[str]:
    """Gate A rule: amplification above 1 needs disclosure in SCRIPT.md."""
    if visual_amplification <= 1.0:
        return []
    text = script_text.lower()
    if "amplif" in text or "exaggerat" in text:
        return []
    return [f"visual_amplification {visual_amplification} > 1.0 without "
            "plain-language amplification disclosure in SCRIPT.md"]
