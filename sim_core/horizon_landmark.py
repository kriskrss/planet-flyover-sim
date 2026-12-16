"""Horizon landmark sky-scale plates (Rig v6 Phase 6, P6.1).

Exact angular subtense for a body whose centre sits at a declared
distance from the observer, plus the Sun-at-Moon-distance engulfment
guard (truth rule T6.1) and a pinned landmark table for horizon
silhouette plates.

Angular diameter is exact, never the small-angle shortcut:

    theta = 2 * asin(R_body / d_centre)

At the mean lunar distance d = 384,400 km that gives the Moon
0.518 deg, Earth 1.899 deg, Jupiter 20.957 deg and the Saturn globe
17.426 deg (41.687 deg across the outer A ring). The Sun cannot be
drawn as a sky disc at that distance: its radius is 695,700 km, so
Earth's centre would sit 311,300 km inside the photosphere. The
guard below hard-fails that spec unless the film declares the 3D
engulfment reveal instead.

Pure NumPy / stdlib. No Blender, no ephemeris.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

MEAN_LUNAR_DISTANCE_KM = 384_400.0
EARTH_MEAN_RADIUS_KM = 6_371.0
SUN_RADIUS_KM = 695_700.0
MOON_RADIUS_KM = 1_737.4
# Outer edge of Saturn's A ring, the visible ring extent used for the
# ring angular diameter. The globe radius stays separate so a card
# never mixes the two numbers.
SATURN_RING_OUTER_RADIUS_KM = 136_775.0

# Mean / nominal radii in km. Earth is the mean radius (the plan's
# 1.90 deg at lunar distance); the rest are equatorial radii from the
# NASA planetary fact sheets, the Sun the IAU nominal solar radius.
BODY_RADII_KM: dict[str, float] = {
    "Sun": SUN_RADIUS_KM,
    "Mercury": 2_439.7,
    "Venus": 6_051.8,
    "Earth": EARTH_MEAN_RADIUS_KM,
    "Moon": MOON_RADIUS_KM,
    "Mars": 3_389.5,
    "Jupiter": 69_911.0,
    "Saturn": 58_232.0,
    "Uranus": 25_362.0,
    "Neptune": 24_622.0,
}

# A body counts as engulfing the observer when its radius reaches
# this fraction of the clear distance from the observer's surface to
# the body centre. 0.95 leaves a guard band so a near-touching disc
# is caught before it visually swallows the horizon plate.
ENGULFMENT_GUARD_FRAC = 0.95


class EngulfmentError(ValueError):
    """A sky disc would engulf the observer (truth rule T6.1)."""


def angular_diameter_deg(radius_km: float, centre_distance_km: float) -> float:
    """Exact angular diameter 2*asin(R/d), degrees.

    Raises EngulfmentError when R >= d: the observer is inside the
    body and no external disc exists to measure.
    """
    radius = float(radius_km)
    dist = float(centre_distance_km)
    if radius <= 0.0 or dist <= 0.0:
        raise ValueError("radius_km and centre_distance_km must be positive")
    if radius >= dist:
        raise EngulfmentError(
            f"body radius {radius:,.0f} km reaches past the observer at "
            f"centre distance {dist:,.0f} km; it cannot render as an "
            "external sky disc (declare the engulfment reveal instead)")
    return math.degrees(2.0 * math.asin(radius / dist))


def body_angular_diameter_deg(body: str,
                              centre_distance_km: float = MEAN_LUNAR_DISTANCE_KM) -> float:
    """Angular diameter of a named body at a centre distance."""
    key = str(body).strip().title()
    if key == "Saturn Rings":
        return angular_diameter_deg(SATURN_RING_OUTER_RADIUS_KM,
                                    centre_distance_km)
    if key not in BODY_RADII_KM:
        raise KeyError(f"no pinned radius for body {body!r}; "
                       f"known: {sorted(BODY_RADII_KM)} plus 'Saturn Rings'")
    return angular_diameter_deg(BODY_RADII_KM[key], centre_distance_km)


def moon_widths(theta_deg: float,
                centre_distance_km: float = MEAN_LUNAR_DISTANCE_KM) -> float:
    """Theta in Moon widths at the same centre distance (exact Moon)."""
    return float(theta_deg) / body_angular_diameter_deg(
        "Moon", centre_distance_km)


def check_sky_disc(body: str, radius_km: float, centre_distance_km: float,
                   observer_radius_km: float = EARTH_MEAN_RADIUS_KM,
                   sun_engulfment_reveal: bool = False) -> dict[str, Any]:
    """Gate one horizon sky disc against the engulfment guard (T6.1).

    Returns a truth dict for an allowed disc. Raises EngulfmentError
    when R >= 0.95 * (d_centre - R_observer) and the spec has not
    declared sun_engulfment_reveal. With the reveal declared the
    return dict carries the engulfment geometry the 3D pullback
    draws, and angular_diameter_deg is None because there is no disc.
    """
    radius = float(radius_km)
    dist = float(centre_distance_km)
    clear = dist - float(observer_radius_km)
    if radius <= 0.0 or dist <= 0.0 or clear <= 0.0:
        raise ValueError("radius, centre distance and clear distance "
                         "must be positive")
    engulfs = radius >= ENGULFMENT_GUARD_FRAC * clear
    if engulfs and not sun_engulfment_reveal:
        depth_centre = radius - dist
        raise EngulfmentError(
            f"{body} radius {radius:,.0f} km at centre distance "
            f"{dist:,.0f} km engulfs the observer "
            f"({depth_centre:,.0f} km past the observer centre); "
            "set sun_engulfment_reveal: true to stage the 3D reveal "
            "or drop the disc (truth rule T6.1)")
    if engulfs:
        return {
            "body": body,
            "mode": "engulfment_reveal",
            "radius_km": radius,
            "centre_distance_km": dist,
            "angular_diameter_deg": None,
            "engulfment_depth_centre_km": radius - dist,
            "engulfment_depth_surface_km": radius - clear,
            "orbit_inside_photosphere": radius > dist,
        }
    theta = angular_diameter_deg(radius, dist)
    return {
        "body": body,
        "mode": "sky_disc",
        "radius_km": radius,
        "centre_distance_km": dist,
        "angular_diameter_deg": theta,
        "moon_widths": moon_widths(theta, dist),
        "engulfment_depth_centre_km": radius - dist,
        "orbit_inside_photosphere": False,
    }


def horizon_truth_table(
        bodies: Iterable[str],
        centre_distance_km: float = MEAN_LUNAR_DISTANCE_KM,
        sun_engulfment_reveal: bool = False) -> list[dict[str, Any]]:
    """Checked truth rows for a horizon plate cast, in cast order."""
    rows = []
    for body in bodies:
        key = str(body).strip().title()
        radius = (SATURN_RING_OUTER_RADIUS_KM if key == "Saturn Rings"
                  else BODY_RADII_KM.get(key))
        if radius is None:
            raise KeyError(f"no pinned radius for body {body!r}")
        rows.append(check_sky_disc(
            key, radius, centre_distance_km,
            sun_engulfment_reveal=sun_engulfment_reveal))
    return rows


# ------------------------------------------------------------ landmarks

@dataclass(frozen=True)
class Landmark:
    """One pinned horizon silhouette.

    height_m is the published structure height, or for terrain the
    summit elevation used as relief above a near-sea-level observer.
    observer_distance_m is the declared viewpoint distance the plate
    is calibrated at; it is a staging choice, not a surveyed fact,
    and the angular height follows from the two numbers exactly.
    profile names the silhouette polygon family the builder draws.
    """

    id: str
    name: str
    height_m: float
    observer_distance_m: float
    lat_deg: float
    lon_deg: float
    profile: str
    source_note: str

    @property
    def angular_height_deg(self) -> float:
        return math.degrees(math.atan2(self.height_m,
                                       self.observer_distance_m))


LANDMARKS: dict[str, Landmark] = {lm.id: lm for lm in (
    Landmark("golden_gate_south_tower", "Golden Gate Bridge South Tower",
             227.4, 4_200.0, 37.8199, -122.4783, "tower",
             "Tower height 227.4 m (746 ft), published bridge facts."),
    Landmark("great_pyramid_giza", "Great Pyramid of Giza",
             138.5, 2_500.0, 29.9792, 31.1342, "pyramid",
             "Current height about 138.5 m, published survey value."),
    Landmark("eiffel_tower", "Eiffel Tower",
             330.0, 2_000.0, 48.8584, 2.2945, "spire",
             "Height 330 m including antennas, published tower facts."),
    Landmark("burj_khalifa", "Burj Khalifa",
             828.0, 5_000.0, 25.1972, 55.2744, "spire",
             "Height 828 m, published building facts."),
    Landmark("statue_of_liberty", "Statue of Liberty",
             93.0, 1_500.0, 40.6892, -74.0445, "tower",
             "Ground to torch 93 m, published monument facts."),
    Landmark("mount_rainier", "Mount Rainier",
             4_392.2, 60_000.0, 46.8523, -121.7603, "mountain",
             "Summit elevation 4,392.2 m used as relief; Earth "
             "curvature drop is not modelled at this distance."),
)}


def get_landmark(landmark_id: str) -> Landmark:
    try:
        return LANDMARKS[str(landmark_id)]
    except KeyError:
        raise KeyError(f"unknown landmark {landmark_id!r}; "
                       f"known: {sorted(LANDMARKS)}") from None


def vertical_fov_deg(fov_x_deg: float, resolution: tuple[int, int] = (1080, 1920)) -> float:
    """Vertical FOV from horizontal FOV and frame aspect."""
    width, height = float(resolution[0]), float(resolution[1])
    return math.degrees(2.0 * math.atan(
        math.tan(math.radians(float(fov_x_deg)) / 2.0) * height / width))


def plate_height_units(angular_height_deg: float, plate_distance_units: float) -> float:
    """Silhouette height on a plate at a scene distance, exact tan."""
    return float(plate_distance_units) * math.tan(
        math.radians(float(angular_height_deg)))


def disc_radius_units(angular_diameter_deg_value: float,
                      disc_distance_units: float) -> float:
    """Drawn disc radius so the disc subtends theta from the camera.

    A flat disc facing the camera at distance L needs radius
    L * tan(theta/2) to subtend theta. That is the plate-space form
    of the same exact angle; the builder uses it so the rendered
    pixel diameter matches 2*asin(R/d) within the Gate A2 tolerance.
    """
    return float(disc_distance_units) * math.tan(
        math.radians(float(angular_diameter_deg_value)) / 2.0)


def disc_pixel_diameter(angular_diameter_deg_value: float,
                        fov_y_deg: float, height_px: int = 1920) -> float:
    """Projected disc diameter in pixels for a vertical FOV."""
    return (math.tan(math.radians(float(angular_diameter_deg_value)) / 2.0)
            / math.tan(math.radians(float(fov_y_deg)) / 2.0) * height_px)


# Silhouette polygons in normalised plate space: x in [-0.5, 0.5],
# y in [0, 1] with y = 1 the pinned angular height. Schematic
# elevation profiles (decision D15), not traced photographs.
_PROFILES: dict[str, tuple[tuple[float, float], ...]] = {
    "tower": ((-0.5, 0.0), (-0.5, 0.06), (-0.10, 0.06), (-0.07, 1.0),
              (0.07, 1.0), (0.10, 0.06), (0.5, 0.06), (0.5, 0.0)),
    "pyramid": ((-0.5, 0.0), (-0.5, 0.04), (-0.16, 0.04), (0.0, 1.0),
                (0.16, 0.04), (0.5, 0.04), (0.5, 0.0)),
    "spire": ((-0.5, 0.0), (-0.5, 0.05), (-0.09, 0.05), (-0.035, 0.72),
              (0.0, 1.0), (0.035, 0.72), (0.09, 0.05), (0.5, 0.05),
              (0.5, 0.0)),
    "mountain": ((-0.5, 0.0), (-0.5, 0.10), (-0.28, 0.34), (-0.12, 0.62),
                 (0.0, 1.0), (0.10, 0.70), (0.24, 0.42), (0.5, 0.12),
                 (0.5, 0.0)),
}


def landmark_plate_points(landmark_id: str, width_units: float,
                          plate_distance_units: float) -> list[tuple[float, float]]:
    """Plate polygon scaled so its peak subtends the pinned angle."""
    landmark = get_landmark(landmark_id)
    height = plate_height_units(landmark.angular_height_deg,
                                plate_distance_units)
    return [(x * float(width_units), y * height)
            for x, y in _PROFILES[landmark.profile]]


def validate_horizon_declaration(decl: Mapping[str, Any]) -> list[str]:
    """Validate a horizon_landmark declaration dict. Returns errors.

    This is the schema the spec_schema wiring should enforce; it
    lives here so the guard runs today from tests and from any bake
    path that reads the declaration before the actor kind lands.
    """
    errors: list[str] = []
    landmark_id = decl.get("landmark")
    if not landmark_id:
        errors.append("horizon_landmark.landmark is required")
    elif str(landmark_id) not in LANDMARKS:
        errors.append(f"horizon_landmark.landmark {landmark_id!r} is not "
                      f"pinned; known: {sorted(LANDMARKS)}")
    distance = float(decl.get("centre_distance_km") or MEAN_LUNAR_DISTANCE_KM)
    if distance <= 0.0:
        errors.append("horizon_landmark.centre_distance_km must be positive")
    bodies = decl.get("bodies") or []
    if not bodies:
        errors.append("horizon_landmark.bodies must name at least one body")
    reveal = bool(decl.get("sun_engulfment_reveal"))
    for body in bodies:
        try:
            horizon_truth_table([str(body)], distance,
                                sun_engulfment_reveal=reveal)
        except (EngulfmentError, KeyError, ValueError) as exc:
            errors.append(str(exc))
    if reveal and not any(str(b).strip().title() == "Sun" for b in bodies):
        errors.append("sun_engulfment_reveal is set but the Sun is not in "
                      "bodies; the reveal needs the body that engulfs")
    return errors
