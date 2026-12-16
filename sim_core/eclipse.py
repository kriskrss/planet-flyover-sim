"""Umbra/penumbra cone geometry (Rig v4 F5.2).

Analytic two-body shadow cones. Distances are centre to centre unless
named otherwise. Ground width uses the cone radius at the surface and
the incidence angle of the shadow axis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

SUN_RADIUS_KM = 696_000.0
MOON_RADIUS_KM = 1_737.4
EARTH_RADIUS_KM = 6_371.0
AU_KM = 149_597_870.7


@dataclass(frozen=True)
class ShadowCone:
    umbra_radius_km: float      # negative means annular (antumbra)
    penumbra_radius_km: float
    umbra_length_km: float      # occulter centre to umbra tip
    total: bool


def shadow_cone(occulter_radius_km: float, sun_occulter_km: float,
                occulter_target_km: float,
                sun_radius_km: float = SUN_RADIUS_KM) -> ShadowCone:
    """Cone radii at a plane occulter_target_km behind the occulter."""
    if sun_occulter_km <= 0 or occulter_target_km < 0:
        raise ValueError("distances must be positive")
    umbra_slope = (sun_radius_km - occulter_radius_km) / sun_occulter_km
    pen_slope = (sun_radius_km + occulter_radius_km) / sun_occulter_km
    r_umbra = occulter_radius_km - umbra_slope * occulter_target_km
    r_pen = occulter_radius_km + pen_slope * occulter_target_km
    length = occulter_radius_km / umbra_slope if umbra_slope > 0 else math.inf
    return ShadowCone(r_umbra, r_pen, length, r_umbra > 0)


def earth_eclipse(moon_distance_km: float,
                  sun_distance_km: float = AU_KM) -> ShadowCone:
    """Cone at Earth's surface on the shadow axis."""
    return shadow_cone(MOON_RADIUS_KM, sun_distance_km - moon_distance_km,
                       moon_distance_km - EARTH_RADIUS_KM)


def ground_track_width_km(cone: ShadowCone,
                          axis_incidence_deg: float = 0.0) -> float:
    """Totality path width; incidence stretches the spot by 1/cos."""
    if not cone.total:
        return 0.0
    cos_i = math.cos(math.radians(axis_incidence_deg))
    if cos_i <= 0.05:
        raise ValueError("shadow axis near tangent; width formula breaks down")
    return 2.0 * cone.umbra_radius_km / cos_i


def shadow_speed_kmh(moon_distance_km: float,
                     earth_rotation_kmh: float = 1_670.0) -> float:
    """Ground shadow speed near the equator, order-of-magnitude model.

    Moon orbital speed projected to the surface minus Earth rotation.
    Declared approximate in disclosure; not a Besselian element.
    """
    moon_orbital_kmh = 2.0 * math.pi * moon_distance_km / (27.321661 * 24.0)
    return moon_orbital_kmh * (1.0 + EARTH_RADIUS_KM / moon_distance_km) \
        - earth_rotation_kmh


def disclosure() -> str:
    return ("Shadow cone is analytic two-body geometry. Ground width and "
            "speed are model values, not Besselian elements.")
